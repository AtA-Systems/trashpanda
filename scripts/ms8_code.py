"""MS8 original Python HumanEval. Keep raw generation files private."""

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from .ms8_aime import MODELS, assemble
from .ms8_choice import paired
from .ms8_humaneval import SHA, extract, items, prompt
from .ms8_wasi import ASSETS, grade

CODER = ("Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242")
ARMS = ("C7", "III", "TTT", "TIT")
CAP = 768


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load(arm):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if arm == "C7":
        name, sha = CODER
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            name,
            revision=sha,
            device_map={"": 0},
            dtype=torch.float16,
            quantization_config=config,
        ).eval()
    else:
        model, _ = assemble(arm)
        name, sha = MODELS["I"]
    if not all(p.is_cuda for p in model.parameters()):
        raise ValueError("offload")
    return model, AutoTokenizer.from_pretrained(name, revision=sha, padding_side="left")


def run(arm):
    import torch
    import transformers

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
    ):
        raise RuntimeError("one T4 required")
    rows = items()
    torch.manual_seed(42)

    def emit(**fields):
        print(json.dumps(fields), flush=True)

    start = time.monotonic()
    with torch.no_grad():
        model, tok = load(arm)
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": prompt(row)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in rows
        ]
        ids = tok(prompts, add_special_tokens=False)["input_ids"]
        emit(
            arm=arm,
            dataset=SHA,
            inputs=digest(json.dumps(ids)),
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            seed=42,
            load_s=time.monotonic() - start,
        )
        start = time.monotonic()
        for i in range(0, len(rows), 4):
            x = tok(
                prompts[i : i + 4],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            y = model.generate(
                **x,
                max_new_tokens=CAP,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
            )[:, x.input_ids.shape[1] :]
            for row, tokens in zip(rows[i : i + 4], y.tolist(), strict=True):
                eos = tok.eos_token_id in tokens
                if eos:
                    tokens = tokens[: tokens.index(tok.eos_token_id) + 1]
                text = tok.decode(tokens, skip_special_tokens=True)
                emit(task_id=row["task_id"], tokens=len(tokens), eos=eos, text=text)
        emit(
            peak_bytes=torch.cuda.max_memory_allocated(),
            inference_s=time.monotonic() - start,
        )


def read(path, rows):
    h, *records, f = map(json.loads, path.read_text().splitlines())
    if (
        h["arm"] not in ARMS
        or h["dataset"] != SHA
        or h["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or h["seed"] != 42
        or not re.fullmatch("[0-9a-f]{64}", h["inputs"])
    ):
        raise ValueError("header")
    if len(records) != 164 or f["inference_s"] <= 0 or f["peak_bytes"] <= 0:
        raise ValueError("incomplete")
    for row, r in zip(rows, records, strict=True):
        if (
            row["task_id"] != r["task_id"]
            or type(r["eos"]) != bool
            or type(r["tokens"]) != int
            or not 1 <= r["tokens"] <= CAP
            or (not r["eos"] and r["tokens"] != CAP)
        ):
            raise ValueError("item")
    return h, records, f


def sanitize(path, rows, assets):
    h, records, f = read(path, rows)
    output = [h]
    for row, r in zip(rows, records, strict=True):
        text = r["text"]
        source = extract(text, row)
        verdict = grade(source, row["test"], row["entry_point"], assets)
        output.append(
            {
                "task_id": r["task_id"],
                "tokens": r["tokens"],
                "eos": r["eos"],
                "raw_sha256": digest(text),
                "source_sha256": digest(source),
                "verdict": verdict,
            }
        )
    output.append(f)
    for record in output:
        print(json.dumps(record))


def score(path, rows):
    h, records, _ = read(path, rows)
    for r in records:
        if (
            set(r)
            != {"task_id", "tokens", "eos", "raw_sha256", "source_sha256", "verdict"}
            or r["verdict"] not in ("pass", "assertion", "syntax", "timeout", "runtime")
            or not all(
                re.fullmatch("[0-9a-f]{64}", r[k])
                for k in ("raw_sha256", "source_sha256")
            )
        ):
            raise ValueError("verdict")
    hits = {r["task_id"]: int(r["verdict"] == "pass") for r in records}
    return {
        "arm": h["arm"],
        "inputs": h["inputs"],
        "correct": sum(hits.values()),
        "n": 164,
        "capped": sum(not r["eos"] for r in records),
        "counts": Counter(r["verdict"] for r in records),
    }, hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--grade", type=Path)
    group.add_argument("--score", type=Path)
    group.add_argument("--validate", action="store_true")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--against", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.arm:
        run(args.arm)
    elif args.validate:
        for row in items():
            if (
                grade(
                    row["prompt"] + row["canonical_solution"],
                    row["test"],
                    row["entry_point"],
                    args.assets,
                )
                != "pass"
            ):
                raise ValueError(row["task_id"])
        print("164 reference solutions passed")
    elif args.grade:
        sanitize(args.grade, items(), args.assets)
    else:
        rows = items()
        result, hits = score(args.score, rows)
        for path in args.against:
            other, ref = score(path, rows)
            if (
                "C7" not in (result["arm"], other["arm"])
                and result["inputs"] != other["inputs"]
            ):
                raise ValueError("prompt mismatch")
            result[other["arm"]] = paired(hits, ref)
        print(json.dumps(result))
