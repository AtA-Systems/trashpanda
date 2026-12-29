"""Qualify one fixed mask independently, then compare on runnable MBPP test."""

import argparse
import json
import math
import time
from pathlib import Path

from . import ms8_baseline58 as b

BOUNDARIES = Path("reports/cognition/COG-EXP-060-boundaries.json")
PIN = "7b95e3be6a14b352533179b39526ca05b2a5b30a870fa4513139a2200d53e0d0"
TEST = "edb85b3de3128081a923ab0b530b2ad2dc5d844eed3b22ea385104da5c073651"
INPUTS = "e1ea8d387cc5a7c11451daea699c99f1d98bcaaaff8f1d6e060d29762dc83ca9"
ANSWERS = "8ca8472ec40fa747e4ba0d90541842dfb4271c4a8e69527fb5b2fe9924cf64d7"
ARMS = ("qualify", "stock", "masked")


def boundary():
    data = BOUNDARIES.read_bytes()
    if b.sha(data) != PIN:
        raise ValueError("boundary receipt")
    return json.loads(data)["boundaries"][-1]


def mask(folder):
    from .ms8_search59 import unpack

    chunks = [(folder / f"part{i}.bin").read_bytes() for i in range(4)]
    parent = boundary()
    if list(map(b.sha, chunks)) != parent["parts"]:
        raise ValueError("mask parts")
    ids = unpack(chunks)
    if (
        len(ids) != 273802
        or b.sha(ids.numpy().astype("<i8").tobytes()) != parent["indices_le_i64"]
    ):
        raise ValueError("mask indices")
    return ids


def plan(arm):
    if arm not in ARMS:
        raise ValueError("arm")
    spec = dict(
        b.plan(), arm=arm, mask=None if arm == "stock" else boundary()["indices_le_i64"]
    )
    if arm != "qualify":
        spec.update(prompts=TEST, inputs=INPUTS, split="test", excluded=[123])
    return spec


def panel(arm):
    spec = plan(arm)
    rows = [
        r
        for r in b.mbpp.items(spec["split"])
        if r["task_id"] not in spec.get("excluded", [])
    ]
    data = b.encode([[r["task_id"], b.mbpp.prompt(r)] for r in rows])
    if b.sha(data) != spec["prompts"]:
        raise ValueError("panel drift")
    return rows, data


def generate(arm, data, folder):
    import torch
    import transformers

    from . import ms8_trace58 as trace
    from .ms8_prune58 import Pruner

    spec = plan(arm)
    if b.sha(data) != spec["prompts"]:
        raise ValueError("prompt digest")
    b.configure()
    pairs = json.loads(data)
    prompts = [q for _, q in pairs]
    start = time.monotonic()
    model, tok = b.stock.load("fp32")
    p = Pruner(model)
    ids = torch.empty(0, dtype=torch.long)
    old = torch.empty(0, dtype=torch.float32)
    if p.audit(ids, old) != b.BASE or len(p.weights) != 72 or p.size != 313786368:
        raise ValueError("stock identity")
    if arm != "stock":
        ids = mask(folder)
        old = p.zero(ids)
        if p.audit(ids, old) != b.BASE:
            raise ValueError("modified identity")
    if (
        b.sha(b.encode(trace.inputs(tok, prompts))) != spec["inputs"]
        or tok.eos_token_id != b.EOS
    ):
        raise ValueError("tokenization")
    torch.cuda.synchronize()

    def emit(record):
        print(b.encode(record).decode(), flush=True)

    emit(
        {
            "plan": spec,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "load_s": time.monotonic() - start,
        }
    )
    start = time.monotonic()
    answers = trace.generate(model, tok, prompts)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if p.audit(ids, old) != b.BASE:
        raise ValueError("post-generation identity")
    for (key, _), tokens in zip(pairs, answers, strict=True):
        emit(
            {
                "id": key,
                "tokens": tokens,
                "text": tok.decode(tokens, skip_special_tokens=True),
            }
        )
    emit({"seconds": elapsed, "peak": torch.cuda.max_memory_allocated()})


def validate(arm, data, keys):
    count = 120 if arm == "qualify" else 256
    lines = data.splitlines()
    if len(keys) != count or len(set(keys)) != count or len(lines) != count + 2:
        raise ValueError("incomplete trace")
    header, *records, timing = [
        json.loads(line, object_pairs_hook=b.stock.gen._object) for line in lines
    ]
    if (
        set(header) != {"plan", "gpu", "torch", "cuda", "transformers", "load_s"}
        or header["plan"] != plan(arm)
        or header["gpu"] != "Tesla T4"
        or header["torch"] != "2.14.1+cu130"
        or header["cuda"] != "13.0"
        or header["transformers"] != "4.57.6"
        or set(timing) != {"seconds", "peak"}
        or not all(
            type(x) in (float, int) and math.isfinite(x) and x > 0
            for x in [header["load_s"], *timing.values()]
        )
    ):
        raise ValueError("runtime or plan")
    for key, r in zip(keys, records, strict=True):
        ids = r["tokens"]
        if (
            set(r) != {"id", "tokens", "text"}
            or type(r["id"]) is not int
            or r["id"] != key
            or not isinstance(r["text"], str)
            or not isinstance(ids, list)
            or not 1 <= len(ids) <= b.CAP
            or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
            or b.EOS in ids[:-1]
            or (ids[-1] != b.EOS and len(ids) < b.CAP)
        ):
            raise ValueError("trace row")
    if arm == "qualify" and b.sha(b.encode([r["tokens"] for r in records])) != ANSWERS:
        raise ValueError("development divergence")
    return header, records, timing


def grade(arm, data):
    rows, _ = panel(arm)
    header, records, timing = validate(arm, data, [r["task_id"] for r in rows])
    results = []
    for row, record in zip(rows, records, strict=True):
        text = record["text"]
        ids = record["tokens"]
        source = b.extract(text)
        verdict = b.mbpp.grade(source, row) if source else "format"
        if source and b.mbpp.grade(source, row) != verdict:
            raise ValueError("unstable WASI verdict")
        results.append(
            {
                "id": record["id"],
                "tokens": len(ids),
                "eos": ids[-1] == b.EOS,
                "token_sha256": b.sha(b.encode(ids)),
                "text_sha256": b.sha(text.encode()),
                "source_sha256": b.sha(source.encode()),
                "verdict": verdict,
            }
        )
    if arm == "qualify":
        raw = Path("reports/cognition/COG-EXP-058-stock.json").read_bytes()
        if (
            b.sha(raw) != json.loads(BOUNDARIES.read_bytes())["baseline"]
            or results != json.loads(raw)["tasks"]
        ):
            raise ValueError("development verdicts")
    return {
        "header": header,
        "timing": timing,
        "private_sha256": b.sha(data),
        "passed": sum(r["verdict"] == "pass" for r in results),
        "tasks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "generate", "grade"))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("file", type=Path)
    parser.add_argument("--mask", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        args.file.write_bytes(panel(args.arm)[1])
    elif args.action == "generate":
        generate(args.arm, args.file.read_bytes(), args.mask)
    else:
        print(
            json.dumps(
                grade(args.arm, args.file.read_bytes()), indent=2, allow_nan=False
            )
        )
