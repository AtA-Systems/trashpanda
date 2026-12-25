"""MS8 ARC-Challenge NF4 sensitivity, using the frozen FP16 input and batch policy."""

import argparse
import json
import time
from pathlib import Path

from .ms8_choice import (
    LETTER_IDS,
    LETTERS,
    batches,
    paired,
    prompt,
    receipt,
    select,
    verify_inputs,
)

ARMS = ("Q4III", "Q4TTT", "Q4TIT", "Q14BBB", "Q14III", "Q14BIB")


def run(combo):
    import torch
    import transformers

    from .ms8_nf4 import assemble_nf4

    panel, rows = select("arc")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name not in ("Tesla T4", "NVIDIA T4") or torch.cuda.device_count() != 1:
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    start = time.monotonic()
    with torch.no_grad():
        model, tok, metadata = assemble_nf4(combo)
        letters = [tok.encode(" " + c, add_special_tokens=False) for c in LETTERS]
        load_s = time.monotonic() - start
        examples = [
            (
                tok.encode(prompt(row), add_special_tokens=False),
                str(row["question_id"]),
                len(row["options"]),
            )
            for row in rows
        ]
        input_sha = verify_inputs(examples, letters, panel)
        cols = torch.tensor(LETTER_IDS, device="cuda")
        print(
            json.dumps(
                {
                    "combo": combo,
                    "gpu": gpu.name,
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "transformers": transformers.__version__,
                    "dataset": panel.test_sha,
                    "seed": 42,
                    "parameters": metadata["parameters"],
                    "nf4": metadata,
                    "load_s": load_s,
                    "input_sha256": input_sha,
                    "prepare_s": time.monotonic() - start - load_s,
                }
            ),
            flush=True,
        )
        for batch in batches(examples):
            x = tok.pad(
                {"input_ids": [item[0] for item in batch]},
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            if not x.attention_mask[:, -1].all():
                raise ValueError("expected left padding")
            pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
            logits = (
                model(**x, position_ids=pos, use_cache=False, logits_to_keep=1)
                .logits[:, 0, :]
                .index_select(1, cols)
            )
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite choice logits")
            for (ids, key, count), scores in zip(batch, logits.tolist(), strict=True):
                print(
                    json.dumps(
                        {"id": key, "tokens": len(ids), "scores": scores[:count]}
                    )
                )
            print(end="", flush=True)
        print(
            json.dumps(
                {
                    "total_s": time.monotonic() - start,
                    "peak_bytes": torch.cuda.max_memory_allocated(),
                }
            )
        )


def metrics(path, rows, panel):
    arm, hits, summary = receipt(path, rows, panel)
    lines = path.read_text().splitlines()
    h = json.loads(lines[0])
    f = json.loads(lines[-1])
    if arm in ARMS:
        if h["nf4"]["parameters"] != h["parameters"]:
            raise ValueError("invalid quantized metadata")
    elif arm not in ("III", "TTT", "TIT") or "nf4" in h:
        raise ValueError("unregistered baseline")
    if h["parameters"] != (14770033664 if arm.startswith("Q14") else 4022468096):
        raise ValueError("parameter count")
    seconds = f["total_s"] - h["load_s"] - h["prepare_s"]
    return {
        "arm": arm,
        **summary,
        "peak_gib": f["peak_bytes"] / 2**30,
        "inference_s": seconds,
        "questions_s": len(rows) / seconds,
        "tokens_s": panel.tokens / seconds,
    }, hits


def compare(path, against, rows, panel):
    result, hits = metrics(path, rows, panel)
    if result["arm"] not in ARMS:
        raise ValueError("expected NF4 candidate")
    contrasts = {}
    for ref in against:
        base, control = metrics(ref, rows, panel)
        name = base["arm"]
        if name == result["arm"] or name in contrasts:
            raise ValueError("duplicate contrast")
        contrasts[name] = {
            **paired(hits, control),
            "peak_gib_delta": result["peak_gib"] - base["peak_gib"],
            "throughput_ratio": result["questions_s"] / base["questions_s"],
        }
    return {**result, "against": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--score", type=Path)
    parser.add_argument("--against", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    if args.score:
        panel, rows = select("arc")
        print(json.dumps(compare(args.score, args.against, rows, panel)))
    elif args.against:
        parser.error("--against requires --score")
    else:
        run(args.arm)
