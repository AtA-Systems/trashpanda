"""Three FP32 endpoints. Private JSONL generation; separate controller-only WASI scoring."""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

from . import ms8_repair56 as repairs
from . import ms8_small as old

ARMS = ("stock", "scramble", "trained")
BASE = "b570713bae9847a0b394cbaa37f3722474ddf5563be7bac0d19cd0852facc9b1"
FINAL = "0cf49e549ee34c4192a6c484a64f2875da1c3d72bbb5f347b5c3619b7349185c"
VALUES = "92a4e7dd6fcd9ec80f5372fb44453308139ca87e8c26fdc72a1603591690cc59"
PRIOR = "91a131f43fd28e86f50c32a6befdb9dc5b8bf4c84041b9dd58088fef094096e9"
CAP = 768


def sha(data):
    return hashlib.sha256(data).hexdigest()


def baseline():
    data = Path("reports/cognition/COG-EXP-051-fp32.json").read_bytes()
    if sha(data) != PRIOR:
        raise ValueError("stock receipt")
    return json.loads(data)


def check(arm, audit):
    counts = audit["changed"]
    sizes = [
        n * 896
        for n in (
            5,
            7,
            1,
            6,
            6,
            8,
            6,
            2,
            1,
            2,
            1,
            2,
            6,
            7,
            34,
            30,
            40,
            56,
            82,
            227,
            332,
            219,
        )
        for _ in range(3)
    ]
    if (
        arm not in ARMS
        or set(audit) != {"base", "changed", "selected_sha256", "state"}
        or audit["base"] != BASE
        or audit["state"] != (FINAL if arm == "trained" else None)
        or not re.fullmatch("[0-9a-f]{64}", audit["selected_sha256"])
        or len(counts) != 66
        or any(
            type(n) is not int or not 0 <= n <= size
            for n, size in zip(counts, sizes, strict=True)
        )
        or (arm == "stock" and any(counts))
        or (arm == "scramble" and min(counts) < 1)
        or (
            arm == "trained" and (counts != sizes or audit["selected_sha256"] != VALUES)
        )
    ):
        raise ValueError("weight audit")


def fresh():
    return [
        ({"key": key}, [{"role": "user", "content": text}])
        for key, text in repairs.prompts()
    ]


def generate(arm):
    import bitsandbytes
    import torch
    import transformers

    from .ms8_weights57 import apply

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in old.gen.GPUS
    ):
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    model, tok = old.load("fp32")
    audit = apply(model, arm)
    check(arm, audit)
    groups = [] if arm == "stock" else old.panels(old.he.items())
    inputs = old.prompts(tok, groups) if groups else []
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
    caps = ([768, 1024] if arm != "stock" else []) + [CAP]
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


def grade(data, arm):
    lines = data.splitlines()
    if len(lines) != (26 if arm == "stock" else 240):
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
    if arm != "stock":
        stock = json.loads(
            Path("reports/cognition/COG-EXP-057-stock.json").read_bytes()
        )
        if stock["inputs"] != meta["inputs"]:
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
    if arm != "stock":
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
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--grade", type=Path)
    args = parser.parse_args()
    if args.grade:
        print(
            json.dumps(
                grade(args.grade.read_bytes(), args.arm), indent=2, allow_nan=False
            )
        )
    else:
        generate(args.arm)
