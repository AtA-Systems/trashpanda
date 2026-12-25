"""AIME 2024: paired free generation, two wordings and a uniform merge."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from .ms8_aime import assemble, extract
from .ms8_choice import paired
from .ms8_merge import _require_t4, assemble_merge

URL = "https://huggingface.co/datasets/HuggingFaceH4/aime_2024/resolve/2fe88a2f1091d5048c0f36abc874fb997b3dd99a/data/train-00000-of-00001.parquet"
SHA = "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf"
CAP = 8192
PROMPTS = {
    "A": r"Please reason step by step, and put your final integer answer within \boxed{}.",
    "B": r"Solve concisely. End with your integer answer in \boxed{}.",
}
ARMS = tuple(c + v for v in PROMPTS for c in ("III", "TTT", "TIT", "AVG"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dataset(path):
    import pyarrow.parquet as pq

    if sha(path.read_bytes()) != SHA:
        raise ValueError("input digest")
    rows = pq.read_table(path, columns=["id", "problem", "answer"]).to_pylist()
    if (
        [r["id"] for r in rows] != list(range(60, 90))
        or len({r["problem"] for r in rows}) != 30
        or not all(re.fullmatch("[0-9]{3}", r["answer"]) for r in rows)
    ):
        raise ValueError("panel")
    return rows


def run(arm, rows):
    import torch
    import transformers

    _require_t4(torch.cuda)
    torch.manual_seed(42)
    start = time.monotonic()

    def emit(**fields):
        print(json.dumps(fields), flush=True)

    with torch.no_grad():
        model, tok = assemble_merge() if arm[:3] == "AVG" else assemble(arm[:3])
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": r["problem"] + "\n" + PROMPTS[arm[-1]]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in rows
        ]
        ids = tok(prompts, add_special_tokens=False)["input_ids"]
        emit(
            arm=arm,
            dataset=SHA,
            inputs=sha(json.dumps(ids).encode()),
            seed=42,
            parameters=model.num_parameters(),
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            load_s=time.monotonic() - start,
        )
        for i in range(0, 30, 5):
            x = tok(
                prompts[i : i + 5],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            y = model.generate(
                **x,
                max_new_tokens=CAP,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )[:, x.input_ids.shape[1] :]
            for row, tokens in zip(rows[i : i + 5], y.tolist(), strict=True):
                eos = tok.eos_token_id in tokens
                if eos:
                    tokens = tokens[: tokens.index(tok.eos_token_id) + 1]
                text = tok.decode(tokens, skip_special_tokens=True)
                emit(
                    id=row["id"],
                    prediction=extract(text),
                    tokens=len(tokens),
                    eos=eos,
                    digest=sha(text.encode()),
                    elapsed_s=time.monotonic() - start,
                )
        emit(
            total_s=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )


def score(path, rows):
    h, *items, f = map(json.loads, path.read_text().splitlines())
    if (
        h["arm"] not in ARMS
        or h["dataset"] != SHA
        or h["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or h["seed"] != 42
        or h["parameters"] != 4022468096
        or not re.fullmatch("[0-9a-f]{64}", h["inputs"])
    ):
        raise ValueError("header")
    if len(items) != 30 or f["total_s"] <= h["load_s"] or f["peak_bytes"] <= 0:
        raise ValueError("incomplete")
    hits = {}
    for r, item in zip(rows, items, strict=True):
        p = item["prediction"]
        n = item["tokens"]
        if (
            r["id"] != item["id"]
            or type(n) != int
            or not 1 <= n <= CAP
            or type(item["eos"]) != bool
            or (not item["eos"] and n != CAP)
            or (p is not None and (type(p) != int or not 0 <= p <= 999))
            or not re.fullmatch("[0-9a-f]{64}", item["digest"])
        ):
            raise ValueError("item")
        hits[r["id"]] = int(p == int(r["answer"]))
    return {
        "arm": h["arm"],
        "inputs": h["inputs"],
        "correct": sum(hits.values()),
        "n": 30,
        "invalid": sum(r["prediction"] is None for r in items),
        "capped": sum(not r["eos"] for r in items),
        "tokens": sum(r["tokens"] for r in items),
    }, hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--score", type=Path)
    parser.add_argument("--against", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    rows = dataset(args.data)
    if args.arm:
        run(args.arm, rows)
    else:
        result, hits = score(args.score, rows)
        for path in args.against:
            other, base = score(path, rows)
            if other["arm"][-1] != result["arm"][-1]:
                raise ValueError("wording mismatch")
            result[other["arm"]] = paired(hits, base)
        print(json.dumps(result))
