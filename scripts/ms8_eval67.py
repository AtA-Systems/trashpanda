"""Matched B/C/D endpoints. Preserve 064 and 065 generation and WASI grading."""

import argparse
import json
import math
import re
import time
from pathlib import Path

from . import ms8_baseline58 as b
from . import ms8_eval61 as fixed
from . import ms8_repair56 as repairs
from . import ms8_small as old
from .ms8_compare57 import BASE, CAP, PRIOR, baseline, fresh, sha
from .ms8_compare65 import controls

TRAIN = {"b": 66, "c": 69, "d": 71}
PINS = {
    "b": "b64cd76fabe54eba09fa1f6354b2289a55bdee5e9b80626625357eecf093e342",
    "c": "01358d1836396fc35b6786173669e05139a74ffa194f29eb6ab45259720491c9",
    "d": "e11ed3f8cfd6448dd7e453015f49af8afbdc1f55de343690f1cde03a3ee2462d",
}


def receipt(arm):
    if arm not in PINS:
        raise ValueError("unregistered endpoint")
    raw = Path(f"reports/cognition/COG-EXP-{TRAIN[arm]:03}-{arm}.json").read_bytes()
    if sha(raw) != PINS[arm]:
        raise ValueError("receipt digest")
    r = json.loads(raw)
    if r["plan"]["arm"] != arm or r["plan"]["steps"] != 26614:
        raise ValueError("training identity")
    return r


def expected(arm):
    r = receipt(arm)
    return {
        "base": BASE,
        "state": r["records"]["26614"]["state"],
        "receipt": PINS[arm],
        "mask": r["plan"]["selection"],
        "count": 273802,
        "step": 26614,
    }


def check(arm, audit):
    if audit != expected(arm):
        raise ValueError("weight audit")


def plan(arm):
    a = expected(arm)
    return dict(
        fixed.plan("masked"),
        arm=arm,
        mask=a["mask"],
        step=a["step"],
        state=a["state"],
        training=a["receipt"],
    )


def endpoint(arm, directory=None):
    import torch

    from . import ms8_train66 as tr

    r = receipt(arm)
    if r["plan"] != tr.plan(arm):
        raise ValueError("plan drift")
    record = r["records"]["26614"]
    directory = directory or Path(f"runs/tp8-train-{TRAIN[arm]:03}/{arm}/26614")
    blobs = [(directory / f"part{i}.pt").read_bytes() for i in range(4)]
    if [sha(x) for x in blobs] != record["parts"]:
        raise ValueError("checkpoint parts")
    ids = tr.mask(arm)
    state, _ = tr.restore(blobs, r["plan"], 26614, ids)
    if (
        tr.fingerprint(state) != record["state"]
        or tr.value_sha(state) != record["selected_sha256"]
    ):
        raise ValueError("state identity")
    values = torch.cat([v["value"] for v in state["records"].values()])
    return ids, state, values


def generate_mbpp(arm, data):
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
    ids, state, values = endpoint(arm)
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


def grade_mbpp(arm, data):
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


def generate_code(arm):
    import bitsandbytes
    import torch
    import transformers

    from . import ms8_train62 as tr

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in old.gen.GPUS
    ):
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    model, tok = old.load("fp32")
    p = tr.Pruner(model)
    if (
        p.audit(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32))
        != BASE
    ):
        raise ValueError("stock identity")
    selected, state, values = endpoint(arm)
    original = p.zero(selected)
    p.restore(selected, values)
    tr.audit(model, selected, original, state)
    audit = expected(arm)
    check(arm, audit)
    groups = old.panels(old.he.items())
    inputs = old.prompts(tok, groups)
    groups.append(fresh())
    inputs.append(
        [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for _, m in groups[-1]
        ]
    )
    ids = tok(inputs[-1], add_special_tokens=False)["input_ids"]
    header = {
        "plan": old.spec("fp32"),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "bnb": bitsandbytes.__version__,
        "load_s": time.monotonic() - start,
        "resident": torch.cuda.memory_allocated(),
        "load_peak": torch.cuda.max_memory_allocated(),
    }

    def emit(**kw):
        print(json.dumps(kw, allow_nan=False), flush=True)

    emit(arm=arm, audit=audit, header=header, inputs=sha(json.dumps(ids).encode()))
    caps = [768, 1024, CAP]
    with torch.no_grad():
        for group, texts, cap in zip(groups, inputs, caps, strict=True):
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for i in range(0, len(group), old.BATCH):
                x = tok(
                    texts[i : i + old.BATCH],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                y = model.generate(
                    **x,
                    max_new_tokens=cap,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                    do_sample=False,
                    temperature=None,
                    top_k=None,
                    top_p=None,
                )[:, x.input_ids.shape[1] :]
                for (identity, _), tokens in zip(
                    group[i : i + old.BATCH], y.tolist(), strict=True
                ):
                    eos = tok.eos_token_id in tokens
                    if eos:
                        tokens = tokens[: tokens.index(tok.eos_token_id) + 1]
                    emit(
                        identity=identity,
                        text=tok.decode(tokens, skip_special_tokens=True),
                        tokens=len(tokens),
                        eos=eos,
                    )
                del x, y
            emit(
                seconds=time.monotonic() - start, peak=torch.cuda.max_memory_allocated()
            )

    tr.audit(model, selected, original, state)


def grade_code(arm, data):
    lines = data.splitlines()
    if len(lines) != 240:
        raise ValueError("incomplete stream")

    def parse(line):
        return json.loads(line, object_pairs_hook=old.gen._object)

    meta = parse(lines[0])
    h = meta["header"]
    prior = baseline()
    check(arm, meta["audit"])
    if (
        set(meta) != {"arm", "audit", "header", "inputs"}
        or meta["arm"] != arm
        or not re.fullmatch("[0-9a-f]{64}", meta["inputs"])
        or h.keys() != prior["header"].keys()
        or any(
            h[k] != prior["header"][k]
            for k in ("gpu", "torch", "cuda", "transformers", "bnb", "plan")
        )
        or not 0 < h["resident"] <= h["load_peak"]
        or not 0 < h["load_s"] < math.inf
    ):
        raise ValueError("header")
    if controls()["stock"]["inputs"] != meta["inputs"]:
        raise ValueError("repair input drift")
    answers = [parse(line) for line in lines[-25:-1]]
    for row, (identity, _) in zip(answers, fresh(), strict=True):
        if (
            set(row) != {"identity", "text", "eos", "tokens"}
            or row["identity"] != identity
            or not isinstance(row["text"], str)
            or type(row["tokens"]) is not int
            or type(row["eos"]) is not bool
            or not 1 <= row["tokens"] <= CAP
            or (not row["eos"] and row["tokens"] != CAP)
        ):
            raise ValueError("repair answer")
    timing = parse(lines[-1])
    if (
        set(timing) != {"peak", "seconds"}
        or not 0 < timing["seconds"] < math.inf
        or not h["resident"] <= timing["peak"] < math.inf
    ):
        raise ValueError("timing")
    rows = repairs.grade([r["text"] for r in answers])
    for r, a in zip(rows, answers, strict=True):
        r.update(tokens=a["tokens"], eos=a["eos"])
    out = {
        **meta,
        "private_sha256": sha(data),
        "repairs": rows,
        "repair_timing": timing,
        "stock_reference": PRIOR,
    }
    stream = b"\n".join([json.dumps(h).encode(), *lines[1:-25]]) + b"\n"
    items = old.he.items()
    result = old.grade(stream, "fp32", items)
    if result != old.grade(stream, "fp32", items):
        raise ValueError("WASI replay")
    out["matched_panels"] = {
        k: v for k, v in result.items() if k not in ("header", "private_sha256")
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("generate", "grade"))
    parser.add_argument("arm", choices=PINS)
    parser.add_argument("panel", choices=("mbpp", "code"))
    parser.add_argument("stream", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "grade":
        grade = grade_mbpp if args.panel == "mbpp" else grade_code
        print(
            json.dumps(
                grade(args.arm, args.stream.read_bytes()), indent=2, allow_nan=False
            )
        )
    elif args.panel == "mbpp":
        generate_mbpp(args.arm, Path("runs/mbpp58/test61.json").read_bytes())
    else:
        generate_code(args.arm)
