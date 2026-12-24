"""MS7 offline assessment. Route once per policy, then replay identical routes through both readers."""

import argparse
import json
import os
import platform
import random
import resource
import sqlite3
import sys
import time
from pathlib import Path

import torch

from scripts.ms7_controls import load_control
from scripts.ms7_data import sha
from scripts.ms7_panel import materialize
from scripts.ms7_score import POLICIES, READERS
from trashpanda.cognition.reader_models import PINS, load_reader
from trashpanda.cognition.readers import Source, render
from trashpanda.cognition.wiki import Index, always_search, route
from trashpanda.cognition.wiki_policy import load_core

BASE = Path(__file__).resolve().parents[1] / "reports/cognition"
PANEL = BASE / "COG-EXP-021-panel.json"
FIT = BASE / "COG-EXP-021-retry.json"


def offline(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        raise PermissionError("offline assessment")


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2)


def load_policy(name, ranker, controls, states):
    if name == "bm25":
        return always_search, 0
    if name in ("native", "scalar"):
        path = (
            ranker / "model.safetensors"
            if name == "native"
            else controls / "scalar-best.pt"
        )
        return load_control(name, ranker, controls), path.stat().st_size
    fits = json.loads(FIT.read_bytes())
    step = fits["best"][name]
    path = states / f"{name}-{step}.pt"
    expected = next(x["sha256"] for x in fits["histories"][name] if x["step"] == step)
    if sha(path) != expected:
        raise ValueError("wrong checkpoint")
    return load_core(path, ranker), path.stat().st_size


def variant(order, case, condition):
    if condition == "absent":
        return [r for r in order if r != case["ref"]]
    if condition == "changed":
        return [case["other"] if r == case["ref"] else r for r in order]
    return order


def requests(panel, docs, index, policy, name):
    for i, c in enumerate(panel["cases"]):
        question = c["question"]
        for condition in ("local", "none", "misleading", "absent", "changed"):
            if condition == "changed" and "other" not in c:
                continue
            local = (
                docs[c["ref"]]
                if condition == "local"
                else docs[c["local"]]
                if condition == "misleading"
                else None
            )
            store = index
            if condition in ("absent", "changed"):
                store = Index([docs[r] for r in variant(panel["order"], c, condition)])
            try:
                t = time.perf_counter()
                d = route(question, local, store, policy)
                ms = (time.perf_counter() - t) * 1000
            finally:
                if store is not index:
                    store.close()
            yield {
                "i": i,
                "policy": name,
                "condition": condition,
                "called": d.called,
                "hits": [p.ref for p, _ in d.hits],
                "selected": d.passage.ref if d.passage else None,
                "status": d.status,
                "route_ms": ms,
                "trace": d.trace,
            }


def routes(args, panel, docs, meta):
    t = time.perf_counter()
    index = Index([docs[r] for r in panel["order"]])
    meta["index_seconds"] = time.perf_counter() - t
    meta["index_bytes"] = len(index._db.serialize())
    meta["controls_sha256"] = sha(args.controls / "controls.json")
    frozen = json.loads((BASE / "COG-EXP-021-controls.json").read_bytes())
    actual = json.loads((args.controls / "controls.json").read_bytes())
    if (
        actual["native"]["thresholds"] != frozen["native"]["thresholds"]
        or actual["scalar"]["sha256"] != frozen["scalar"]["sha256"]
    ):
        raise ValueError("unfrozen calibration")
    t = time.perf_counter()
    policy, size = load_policy(args.stage, args.ranker, args.controls, args.states)
    meta["load_seconds"] = time.perf_counter() - t
    meta["artifact_bytes"] = size
    try:
        with (args.out / f"{args.stage}.jsonl").open("x") as f:
            for row in requests(panel, docs, index, policy, args.stage):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if row["status"] in ("error", "invalid"):
                    raise ValueError("route error at " + str(row["i"]))
    finally:
        index.close()


def read_one(row, reader, question, docs, cache):
    selected = row["selected"]
    result = {**row, "span": None, "reader_ms": 0.0, "cached": False}
    if selected is None:
        return result
    p = docs[selected]
    k = (reader.reader_id, p.text, question)
    t = time.perf_counter()
    result["cached"] = k in cache
    if k not in cache:
        cache[k] = reader.answer(p.text, question)
    response = render(
        Source(p.ref, p.url, p.text),
        cache[k],
        supports_no_answer=reader.supports_no_answer,
    )
    result["reader_ms"] = (time.perf_counter() - t) * 1000
    result["status"] = response["status"]
    if response["status"] == "quote":
        cite = response["citation"]
        result["span"] = [cite["start"], cite["end"]]
        result["citation"] = cite
    return result


def read_all(args, panel, docs, meta):
    import transformers

    meta["transformers"] = transformers.__version__
    meta["pins"] = PINS[args.stage]
    meta["artifact_bytes"] = sum(
        (args.models / args.stage / p).stat().st_size for p in PINS[args.stage]
    )
    rows = []
    for policy in POLICIES:
        path = args.out / f"{policy}.jsonl"
        record = json.loads((args.out / f"{policy}.json").read_bytes())
        if record["sha256"] != sha(path) or record["panel"] != meta["panel"]:
            raise ValueError("routing receipt")
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    for i, c in enumerate(panel["cases"]):
        for condition, k in [("direct", "ref"), ("direct_bad", "local")]:
            rows.append(
                {
                    "i": i,
                    "policy": "direct",
                    "condition": condition,
                    "called": False,
                    "hits": [],
                    "selected": c[k],
                    "status": "read",
                    "route_ms": 0.0,
                    "trace": [],
                }
            )
    random.Random(11).shuffle(rows)
    cache = {}
    t = time.perf_counter()
    reader = load_reader(args.stage, args.models)
    meta["load_seconds"] = time.perf_counter() - t
    with (args.out / f"{args.stage}.jsonl").open("x") as f:
        for j, row in enumerate(rows):
            question = panel["cases"][row["i"]]["question"]
            r = read_one(row, reader, question, docs, cache)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            if j % 500 == 0:
                print(args.stage, j, len(cache), flush=True)
    meta["unique_reads"] = len(cache)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=(*POLICIES, *READERS))
    for field in ("snapshot", "ranker", "controls", "states", "models", "out"):
        a.add_argument(field, type=Path)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True)
    sys.addaudithook(offline)
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(11)
    start = time.perf_counter()
    panel = json.loads(PANEL.read_bytes())
    docs = materialize(args.snapshot, panel)
    pin = json.loads((BASE / "COG-EXP-021-ranker.json").read_bytes())["sha256"][
        "tokenizer.json"
    ]
    if sha(args.ranker / "tokenizer.json") != pin:
        raise ValueError("tokenizer")
    meta = {
        "stage": args.stage,
        "panel": sha(PANEL),
        "runner": sha(Path(__file__)),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "threads": 1,
    }
    (routes if args.stage in POLICIES else read_all)(args, panel, docs, meta)
    meta.update(
        seconds=time.perf_counter() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sha256=sha(args.out / f"{args.stage}.jsonl"),
    )
    write(args.out / f"{args.stage}.json", meta)
    print(args.stage, meta["seconds"], meta["peak_rss_kib"], flush=True)


if __name__ == "__main__":
    main()
