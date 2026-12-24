"""Offline CPU audit of train_ms7 event prefixes and retained best/latest states."""

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch

from trashpanda import checkpoint as cp
from trashpanda.cognition import wiki_core

RUNS = {"pre11": 11, "scratch11": 11, "scratch23": 23}
RUNNER = Path(__file__).with_name("train_ms7.py")
REPORTS = RUNNER.resolve().parents[1] / "reports/cognition"
RECEIPT = REPORTS / "COG-EXP-021-prepare.json"
RANKER = REPORTS / "COG-EXP-021-ranker.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def fields(event, keys):
    require(
        set(event) == set(keys.split()) | {"tag"}, f"unexpected {event['tag']} fields"
    )


def evaluate(event, targets, n):
    require(type(event["n"]) is int and event["n"] == n, "sample count")
    require(len(event["targets"]) == len(event["predictions"]) == 4, "view count")
    counts = []
    for v, (a, b) in enumerate(
        zip(event["targets"], event["predictions"], strict=True)
    ):
        for text in (a, b):
            require(
                re.fullmatch(rf"(?:0[0-{1 if v < 2 else 5}]){{{n}}}", text),
                "action encoding",
            )
        y = bytes.fromhex(a)
        require(all(i < 5 if v == 2 else i == (0, 1, None, 5)[v] for i in y), "target")
        counts.append(sum(i == j for i, j in zip(y, bytes.fromhex(b), strict=True)))
    require(
        targets.setdefault(n, event["targets"]) == event["targets"], "changed targets"
    )
    require(
        counts == event["correct"] and all(type(c) is int for c in event["correct"]),
        "correct counts",
    )
    return sum(counts)


def schedule(histories):
    """Yield mandatory training events, consulting replayed decisions between rounds."""
    yield "restored", 16, None
    active = list(RUNS)
    for step in [64, *range(250, 20001, 250)]:
        yield "progress", step, active
        if step % 1250 == 0:
            for name in active:
                yield "validation", step, name
            active = [name for name in active if not histories[name][-1]["stopped"]]
            if not active:
                return


def replay(events):
    setup = events[0]
    fields(setup, "hardware memory torch cuda python data runner wiki_core")
    require(setup["tag"] == "setup" and "T4" in setup["hardware"], "setup")
    require(type(setup["memory"]) is int and setup["memory"] > 0, "device memory")
    for key in ("torch", "cuda", "python"):
        require(isinstance(setup[key], str) and setup[key], key)
    for key, path in [
        ("data", RECEIPT),
        ("runner", RUNNER),
        ("wiki_core", Path(wiki_core.__file__)),
    ]:
        require(setup[key] == digest(path), f"{key} digest")

    histories = {name: [] for name in RUNS}
    latest = dict.fromkeys(RUNS, 0)
    best = dict.fromkeys(RUNS, 0)
    high = dict.fromkeys(RUNS, -1)
    targets, weak = {}, {}
    expected = schedule(histories)
    pending = next(expected)
    reason = "partial"
    reserved = 0
    for e in events[1:]:
        tag = e["tag"]
        require(reason == "partial", "event after end")
        if tag in ("progress", "end"):
            require(
                type(e["reserved"]) is int
                and reserved <= e["reserved"] <= setup["memory"],
                "reserved memory",
            )
            reserved = e["reserved"]
        if tag == "end":
            fields(e, "reason peak reserved latest best")
            reason = e["reason"]
            require(reason == ("budget" if pending else "complete"), "end reason")
            require(type(e["peak"]) is int and 0 < e["peak"] <= reserved, "peak memory")
            for key, steps in [("latest", latest), ("best", best)]:
                require(
                    e[key] == steps and all(type(s) is int for s in e[key].values()),
                    key,
                )
            continue
        require(type(e["step"]) is int, "step")
        step = e["step"]
        if tag == "weak":
            fields(e, "name step n correct targets predictions")
            eligible = [name for name in RUNS if best[name] and name not in weak]
            require(
                eligible and e["name"] == eligible[0] and step == best[e["name"]],
                "weak selection",
            )
            evaluate(e, targets, 1800)
            weak[e["name"]] = e["correct"]
            continue
        require(
            not weak and pending and (tag, step) == pending[:2], "training event order"
        )
        if tag == "restored":
            fields(e, "step validation_and_save_seconds")
            probe = e["validation_and_save_seconds"]
            require(number(probe) and probe >= 0, "probe duration")
        elif tag == "progress":
            fields(e, "step active seconds remaining reserved")
            require(e["active"] == pending[2], "active lanes")
            require(
                number(e["seconds"]) and e["seconds"] >= 0 and number(e["remaining"]),
                "progress time",
            )
        else:
            fields(
                e,
                "name step loss best_step stopped sha256 n correct targets predictions",
            )
            name = e["name"]
            require(name == pending[2], "validation order")
            require(number(e["loss"]) and e["loss"] >= 0, "loss")
            require(re.fullmatch("[0-9a-f]{64}", e["sha256"]), "checkpoint digest")
            score = evaluate(e, targets, 128)
            if score > high[name]:
                high[name], best[name] = score, step
            stopped = step >= 5000 and step - best[name] >= 5000
            require(
                type(e["best_step"]) is int and e["best_step"] == best[name],
                "earliest best",
            )
            require(e["stopped"] is stopped, "stop decision")
            latest[name] = step
            histories[name].append(
                {
                    "step": step,
                    "best_step": best[name],
                    "best": high[name],
                    "stopped": stopped,
                    "sha256": e["sha256"],
                    "loss": e["loss"],
                    "correct": e["correct"],
                }
            )
        pending = next(expected, None)
    return {
        "reason": reason,
        "latest": latest,
        "best": best,
        "histories": histories,
        "weak": weak,
    }


def check_tensor(t, ref):
    require(
        isinstance(t, torch.Tensor)
        and t.shape == ref.shape
        and t.dtype == ref.dtype
        and torch.isfinite(t).all().item(),
        "invalid or nonfinite tensor",
    )


def check_optimizer(model, saved, name, step):
    base = list(model.backbone_parameters())
    base_ids = {id(q) for q in base}
    top = [p for p in model.parameters() if id(p) not in base_ids]
    opt = torch.optim.AdamW([{"params": base}, {"params": top}])
    factor = (1 + math.cos(math.pi * (step - 1000) / 19000)) / 2
    groups = saved["param_groups"]
    require(
        set(saved) == {"param_groups", "state"} and len(groups) == 2, "optimizer groups"
    )
    for index, (g, ref) in enumerate(
        zip(groups, opt.state_dict()["param_groups"], strict=True)
    ):
        peak = 2e-5 if index == 0 and name == "pre11" else 3e-4
        require(
            g["params"] == ref["params"]
            and g["peak"] == peak
            and math.isclose(g["lr"], peak * factor, rel_tol=1e-13),
            "optimizer schedule",
        )
        for key in (
            "betas",
            "eps",
            "weight_decay",
            "amsgrad",
            "maximize",
            "capturable",
            "differentiable",
            "foreach",
        ):
            require(g[key] == ref[key], f"optimizer {key}")
        require(
            g["fused"] is True and g.get("decoupled_weight_decay", True) is True,
            "AdamW",
        )
    states = saved["state"]
    require(set(states) == set(range(len(base) + len(top))), "optimizer coverage")
    for i, param in enumerate(base + top):
        state = states[i]
        require(set(state) == {"step", "exp_avg", "exp_avg_sq"}, "optimizer slots")
        check_tensor(state["step"], torch.empty(()))
        require(state["step"].item() == step, "optimizer step")
        for key in ("exp_avg", "exp_avg_sq"):
            check_tensor(state[key], param)
        require((state["exp_avg_sq"] >= 0).all().item(), "negative second moment")
    opt.load_state_dict(saved)


def check_rng(rng):
    require(set(rng) == {"python", "numpy", "torch", "cuda"}, "RNG keys")
    random.Random(0).setstate(cp._restore_rng_value(rng["python"]))
    np.random.RandomState(0).set_state(cp._restore_rng_value(rng["numpy"]))
    torch.Generator().set_state(rng["torch"])
    require(len(rng["cuda"]) == 1, "CUDA RNG count")
    cuda = rng["cuda"][0]
    require(
        cuda.dtype == torch.uint8 and cuda.ndim == 1 and cuda.numel() >= 16, "CUDA RNG"
    )


def checkpoint(path, name, row, setup, ranker):
    require(digest(path) == row["sha256"], f"digest mismatch: {path.name}")
    p = torch.load(path, map_location="cpu", weights_only=True)
    step, seed = row["step"], RUNS[name]
    tokens = p["state"]["consumed_tokens"]
    require(
        type(tokens) is int and 192 * step <= tokens <= 192 * 256 * step, "token count"
    )
    expected = {
        "format": "trashpanda.checkpoint.v1",
        "version": cp.CHECKPOINT_VERSION,
        "state": cp.TrainingState(step, tokens, step * 2).to_dict(),
        "config": {
            "name": name,
            "seed": seed,
            "max": 20000,
            "batch": 64,
            "script": setup["runner"],
        },
        "sampler": {"next_step": step + 1, "seed": seed},
        "data_identity": setup["data"],
        "tokenizer": ranker,
        "tokenizer_files": {},
        "scheduler": None,
        "extra": {
            "best": row["best"],
            "best_step": row["best_step"],
            "scaler": {
                "scale": 32,
                "growth_factor": 2.0,
                "backoff_factor": 0.5,
                "growth_interval": 1000000,
                "_growth_tracker": step,
            },
        },
    }
    require(
        set(p) == set(expected) | {"model", "optimizer", "rng"}, "full SDK checkpoint"
    )
    for key, value in expected.items():
        require(p[key] == value, f"checkpoint {key}")
    check_rng(p["rng"])
    model = wiki_core.WikiCore()
    for key, ref in model.state_dict().items():
        check_tensor(p["model"][key], ref)
    model.load_state_dict(p["model"], strict=True)
    check_optimizer(model, p["optimizer"], name, step)
    return tokens


def verify(root):
    root = Path(root)
    receipt = json.loads(RECEIPT.read_bytes())
    require(receipt["ranker_sha256"] == digest(RANKER), "ranker digest")
    ranker = json.loads(RANKER.read_bytes())
    with (root / "events.jsonl").open() as f:
        events = [json.loads(line, object_pairs_hook=unique) for line in f]
    require(events, "missing setup")
    result = replay(events)
    tokens = {}
    for name, rows in result["histories"].items():
        previous = 0
        for row in rows:
            step = row["step"]
            if step not in (result["best"][name], result["latest"][name]):
                continue
            path = root / f"{name}-{step}.pt"
            count = checkpoint(path, name, row, events[0], ranker)
            require(
                count > previous
                and tokens.setdefault((RUNS[name], step), count) == count,
                "token history",
            )
            previous = row["consumed_tokens"] = count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        result = verify(args.root)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(f"verification failed: {exc}")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
