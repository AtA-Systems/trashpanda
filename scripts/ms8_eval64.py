"""Final scalar endpoint only, using the frozen 061 test stream and grader."""

import argparse
import json
import math
import time
from pathlib import Path

from . import ms8_baseline58 as b
from . import ms8_eval61 as fixed

ARMS = ("scalar",)
FINAL = Path("runs/tp8-train-062/scalar/26614")
STATE = "dcf54de42d5beb1d9f6ec7fed0b458664e316b7aab680bcadcbd4b1d5a25fcf4"
RECEIPT = "f990d634de1bf4c2d037389db23685ffb8fcd10d8061cb8922f60340b24c3f0d"


def plan(arm):
    if arm not in ARMS:
        raise ValueError("arm")
    return dict(
        fixed.plan("masked"), arm=arm, step=26614, state=STATE, training=RECEIPT
    )


def endpoint(folder, directory=FINAL):
    import torch

    from . import ms8_train62 as tr

    raw = Path("reports/cognition/COG-EXP-062-scalar.json").read_bytes()
    if b.sha(raw) != RECEIPT:
        raise ValueError("receipt")
    record = json.loads(raw)["records"]["26614"]
    blobs = [(directory / f"part{i}.pt").read_bytes() for i in range(4)]
    if [b.sha(x) for x in blobs] != record["parts"]:
        raise ValueError("checkpoint parts")
    ids = fixed.mask(folder)
    state, _ = tr.restore(blobs, tr.plan(), 26614, ids)
    if tr.fingerprint(state) != STATE or record["state"] != STATE:
        raise ValueError("checkpoint fingerprint")
    values = torch.cat([r["value"] for r in state["records"].values()])
    if (
        b.sha(values.numpy().tobytes())
        != "b1cf915ef7dff2aab3254797a46a3bd5d4584086db125587285d042690b6e264"
    ):
        raise ValueError("selected weights")
    return ids, state, values


def generate(arm, data, folder):
    import torch
    import transformers

    from . import ms8_trace58 as trace
    from . import ms8_train62 as tr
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
    ids, state, values = endpoint(folder)
    old = p.zero(ids)
    p.restore(ids, values)
    tr.audit(model, ids, old, state)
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
    tr.audit(model, ids, old, state)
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
    count = 256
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
    return header, records, timing


def grade(arm, data):
    rows, _ = fixed.panel("masked")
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
        args.file.write_bytes(fixed.panel("masked")[1])
    elif args.action == "generate":
        generate(args.arm, args.file.read_bytes(), args.mask)
    else:
        print(
            json.dumps(
                grade(args.arm, args.file.read_bytes()), indent=2, allow_nan=False
            )
        )
