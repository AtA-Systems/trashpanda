"""Direct choice on MMLU-Pro (default) or AI2 ARC-Challenge (--dataset arc).

python -m scripts.ms8_choice --combo III > III.jsonl
python -m scripts.ms8_choice --score III.jsonl
python -m scripts.ms8_choice --score ITI.jsonl --against III.jsonl TTT.jsonl
"""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, namedtuple
from pathlib import Path

from .ms8_aime import assemble
from .ms8_mmlu import LETTERS, TEST_SHA256, load_test, validate

N = 12032
INPUT_SHA = "3ef7e8e5f3c8b3c13fcd7ced057c43771fed6216d51656ee58c701d5e5c12e28"
LETTER_IDS = [362, 425, 356, 422, 468, 434, 479, 472, 358, 619]


Panel = namedtuple("Panel", "test_sha input_sha tokens")
MMLU = Panel(TEST_SHA256, INPUT_SHA, 2388569)


def select(dataset):
    if dataset == "arc":
        from . import ms8_arc as arc

        return Panel(arc.TEST_SHA256, arc.INPUT_SHA, arc.TOTAL_TOKENS), arc.items()
    if dataset != "mmlu":
        raise ValueError("unknown dataset")
    return MMLU, items()


def verify_inputs(examples, letters, panel=MMLU):
    if letters != [[i] for i in LETTER_IDS]:
        raise ValueError("unexpected choice tokens")
    digest = hashlib.sha256(
        json.dumps(examples, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != panel.input_sha:
        raise ValueError("tokenized question mismatch")
    return digest


def items():
    rows = load_test()
    if len(rows) != N or len({str(row["question_id"]) for row in rows}) != N:
        raise ValueError("incomplete or duplicate questions")
    for row in rows:
        validate(row)
    return rows


def prompt(row):
    # No chat template: the assistant prefix, including the reasoning state,
    # otherwise differs between native Thinking and Instruct checkpoints.
    choices = [
        f"{letter}. {option}"
        for letter, option in zip(LETTERS, row["options"], strict=False)
    ]
    return (
        "Choose the best answer.\n"
        + row["question"]
        + "\n"
        + "\n".join(choices)
        + "\nAnswer:"
    )


def batches(examples, budget=4096, max_batch=16):
    batch = []
    for ids, key, count in sorted(examples, key=lambda x: (len(x[0]), x[1])):
        if batch and (len(batch) == max_batch or (len(batch) + 1) * len(ids) > budget):
            yield batch
            batch = []
        batch.append((ids, key, count))
    if batch:
        yield batch


def run(combo, dataset="mmlu"):
    import torch
    import transformers

    panel, rows = select(dataset)
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name not in ("Tesla T4", "NVIDIA T4") or torch.cuda.device_count() != 1:
        raise RuntimeError("one T4 required")
    torch.manual_seed(42)
    start = time.monotonic()
    with torch.no_grad():
        model, tok = assemble(combo)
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
                    "parameters": model.num_parameters(),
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


def evaluate(predictions, rows):
    solved = {}
    gold = {str(row["question_id"]): row for row in rows}
    counts, correct = Counter(), Counter()
    for pred in predictions:
        row = gold.pop(pred["id"], None)
        if row is None:
            raise ValueError("duplicate or unknown question")
        scores = pred["scores"]
        if len(scores) != len(row["options"]) or not all(
            type(x) in (float, int) and math.isfinite(x) for x in scores
        ):
            raise ValueError("invalid scores")
        counts[row["category"]] += 1
        solved[pred["id"]] = int(LETTERS[scores.index(max(scores))] == row["answer"])
        correct[row["category"]] += solved[pred["id"]]
    if gold or not counts:
        raise ValueError("missing questions")
    return solved, {
        "n": sum(counts.values()),
        "correct": sum(correct.values()),
        "accuracy": 100 * sum(correct.values()) / sum(counts.values()),
        "categories": {k: [correct[k], counts[k]] for k in sorted(counts)},
    }


def score(predictions, rows):
    return evaluate(predictions, rows)[1]


def paired(candidate, parent):
    import numpy as np

    if not candidate or candidate.keys() != parent.keys():
        raise ValueError("unmatched question IDs")
    delta = Counter(candidate[k] - parent[k] for k in candidate)
    n = len(candidate)
    # Resampling paired outcomes is equivalent to drawing their three counts.
    probabilities = [delta[x] / n for x in (1, -1, 0)]
    draws = np.random.default_rng(42).multinomial(n, probabilities, size=10000)
    samples = 100 * (draws[:, 0] - draws[:, 1]) / n
    return {
        "wins": delta[1],
        "losses": delta[-1],
        "ties": delta[0],
        "delta_pp": 100 * (delta[1] - delta[-1]) / n,
        "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
    }


def receipt(path, rows, panel=MMLU):
    header, *records, end = map(json.loads, path.read_text().splitlines())
    if (
        header["dataset"] != panel.test_sha
        or header["input_sha256"] != panel.input_sha
        or header["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or header["seed"] != 42
        or header["transformers"] != "4.57.6"
        or end["peak_bytes"] <= 0
        or not end["total_s"] > header["load_s"] + header["prepare_s"]
        or sum(p["tokens"] for p in records) != panel.tokens
    ):
        raise ValueError("invalid receipt")
    return header["combo"], *evaluate(records, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--combo", choices=["III", "TTT", "ITI", "TIT", "IIT", "TII", "ITT", "TTI"]
    )
    mode.add_argument("--score", type=Path)
    parser.add_argument("--against", nargs="+", type=Path, default=[])
    parser.add_argument("--dataset", choices=("mmlu", "arc"), default="mmlu")
    args = parser.parse_args()
    if args.score:
        panel, rows = select(args.dataset)
        name, solved, result = receipt(args.score, rows, panel)
        comparisons = {}
        for path in args.against:
            other, baseline, _ = receipt(path, rows, panel)
            if other == name or other in comparisons or other not in ("III", "TTT"):
                parser.error("expected distinct intact parents")
            comparisons[other] = paired(solved, baseline)
        print(json.dumps({"combo": name, **result, "against": comparisons}))
    elif args.against:
        parser.error("--against requires --score")
    else:
        run(args.combo, args.dataset)
