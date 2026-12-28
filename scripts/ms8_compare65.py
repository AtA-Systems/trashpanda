"""Frozen 057 generation and grading with only the final 062 weights."""

import argparse
import json
import math
import re
import time
from pathlib import Path

from . import ms8_eval64 as endpoint
from . import ms8_repair56 as repairs
from . import ms8_small as old
from .ms8_compare57 import BASE, CAP, PRIOR, baseline, fresh, sha

ARMS = ("scalar",)
CONTROLS = {
    "stock": "b65b3763df4bb516504f26b96bb5bd3c30b84f3a12ea26ff616ee5f4675a26ad",
    "scramble": "5f49e650064eb7c6e293f1a0b3e0434510434419fff20d7d887a6e3ed62bb58c",
    "trained": "7889377d9bb3fd5adcd8d4dbd6a5b3eee35b42fc9983c48baae87615f35bb139",
}


def controls():
    result = {}
    for name, digest in CONTROLS.items():
        data = Path(f"reports/cognition/COG-EXP-057-{name}.json").read_bytes()
        if sha(data) != digest:
            raise ValueError("control drift")
        result[name] = json.loads(data)
    result["stock"]["matched_panels"] = baseline()
    return result


def expected():
    return {
        "base": BASE,
        "state": endpoint.STATE,
        "receipt": endpoint.RECEIPT,
        "mask": endpoint.fixed.boundary()["indices_le_i64"],
        "count": 273802,
        "step": 26614,
    }


def check(arm, audit):
    if arm != "scalar" or audit != expected():
        raise ValueError("weight audit")


def generate(arm):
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
    selected, state, values = endpoint.endpoint(tr.MASK)
    original = p.zero(selected)
    p.restore(selected, values)
    tr.audit(model, selected, original, state)
    audit = expected()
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


def grade(data, arm):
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
