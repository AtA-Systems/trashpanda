"""Stock MBPP development trace for cumulative pruning. Keep token streams private."""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

from . import ms8_mbpp as mbpp
from . import ms8_small as stock

BASE = "b570713bae9847a0b394cbaa37f3722474ddf5563be7bac0d19cd0852facc9b1"
PROMPTS = "e8941447f6e387a30bb7043c87cb41cfa0c3501a3c596daf9e72c556151b76cd"
INPUTS = "57d300b290b803fb72dc9922f8ba6fae54b101debb269b9f28dee1daf31b6db8"
EOS = 151645
CAP = 512


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def prepare(rows):
    data = encode([[r["task_id"], mbpp.prompt(r)] for r in rows])
    if sha(data) != PROMPTS:
        raise ValueError("development prompt drift")
    return data


def plan():
    return {
        "model": stock.MODEL,
        "revision": stock.REV,
        "base": BASE,
        "prompts": PROMPTS,
        "inputs": INPUTS,
        "mbpp": mbpp.REVISION,
        "split": "train",
        "seed": 42,
        "batch": 8,
        "cap": CAP,
        "dtype": "float32",
        "attention": "sdpa",
    }


def configure():
    import torch

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in stock.gen.GPUS
    ):
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False


def generate(data):
    import torch
    import transformers

    from . import ms8_trace58 as trace
    from .ms8_edit_pilot import audit

    if sha(data) != PROMPTS:
        raise ValueError("prompt digest")
    configure()
    pairs = json.loads(data)
    prompts = [q for _, q in pairs]
    start = time.monotonic()
    model, tok = stock.load("fp32")
    if audit(model, {"records": {}}, {"records": {}}) != (BASE, []):
        raise ValueError("stock identity")
    inputs = trace.inputs(tok, prompts)
    if sha(encode(inputs)) != INPUTS or tok.eos_token_id != EOS:
        raise ValueError("tokenization")
    torch.cuda.synchronize()
    print(
        encode(
            {
                "plan": plan(),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "load_s": time.monotonic() - start,
            }
        ).decode(),
        flush=True,
    )
    start = time.monotonic()
    answers = trace.generate(model, tok, prompts)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    for (key, _), ids in zip(pairs, answers, strict=True):
        print(
            encode(
                {
                    "id": key,
                    "tokens": ids,
                    "text": tok.decode(ids, skip_special_tokens=True),
                }
            ).decode(),
            flush=True,
        )
    print(
        encode(
            {"seconds": seconds, "peak": torch.cuda.max_memory_allocated()}
        ).decode(),
        flush=True,
    )


def extract(text):
    if "```" not in text:
        return text.strip()
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    return blocks[0].strip() if len(blocks) == 1 and text.count("```") == 2 else ""


def validate(data, keys):
    lines = data.splitlines()
    if len(keys) != 120 or len(set(keys)) != 120 or len(lines) != 122:
        raise ValueError("incomplete development trace")
    header, *records, timing = [
        json.loads(line, object_pairs_hook=stock.gen._object) for line in lines
    ]
    if (
        set(header) != {"plan", "gpu", "torch", "cuda", "transformers", "load_s"}
        or header["plan"] != plan()
        or header["gpu"] not in stock.gen.GPUS
        or header["transformers"] != "4.57.6"
        or header["torch"] != "2.14.1+cu130"
        or header["cuda"] != "13.0"
        or set(timing) != {"seconds", "peak"}
        or not all(
            type(v) in (int, float) and math.isfinite(v) and v > 0
            for v in (header["load_s"], *timing.values())
        )
    ):
        raise ValueError("header or timing")
    for key, r in zip(keys, records, strict=True):
        ids = r["tokens"]
        if (
            set(r) != {"id", "tokens", "text"}
            or type(r["id"]) is not int
            or r["id"] != key
            or not isinstance(r["text"], str)
            or not isinstance(ids, list)
            or not 1 <= len(ids) <= CAP
            or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
            or EOS in ids[:-1]
            or (len(ids) < CAP and ids[-1] != EOS)
        ):
            raise ValueError("trace row")
    return header, records, timing


def grade(data):
    rows = mbpp.items("train")
    prepare(rows)
    h, records, timing = validate(data, [r["task_id"] for r in rows])
    results = []
    for row, record in zip(rows, records, strict=True):
        text = record["text"]
        ids = record["tokens"]
        source = extract(text)
        verdict = mbpp.grade(source, row) if source else "format"
        if source and mbpp.grade(source, row) != verdict:
            raise ValueError("unstable WASI verdict")
        results.append(
            {
                "id": record["id"],
                "tokens": len(ids),
                "eos": ids[-1] == EOS,
                "token_sha256": sha(encode(ids)),
                "text_sha256": sha(text.encode()),
                "source_sha256": sha(source.encode()),
                "verdict": verdict,
            }
        )
    return {
        "header": h,
        "timing": timing,
        "private_sha256": sha(data),
        "passed": sum(x["verdict"] == "pass" for x in results),
        "tasks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "generate", "grade"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        with args.file.open("xb") as out:
            out.write(prepare(mbpp.items("train")))
    elif args.action == "generate":
        generate(args.file.read_bytes())
    else:
        print(json.dumps(grade(args.file.read_bytes()), indent=2, allow_nan=False))
