"""Audit full AIME receipts. python -m scripts.ms8_compare DATA RECEIPT [RECEIPT ...]

Use ms8_aime --score for the primary metric. Bootstrap intervals describe item
variation only, not sampling across seeds, model selection or benchmark contamination.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from .ms7_score import paired
from .ms8_aime import dataset


def audit(records, gold):
    if len(records) != 33 or len(gold) != 30:
        raise ValueError("incomplete receipt")
    meta, load, *rows, end = records
    if (
        not re.fullmatch("[IT]{3}", meta["combo"])
        or meta["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or meta["seed"] != 42
        or meta["transformers"] != "4.57.6"
        or not 0 < end["peak_bytes"] <= meta["bytes"]
        or load["parameters"] <= 0
    ):
        raise ValueError("unexpected runtime")
    times = [load["load_s"], *(p["elapsed_s"] for p in rows), end["total_s"]]
    if not all(math.isfinite(t) and t > 0 for t in times) or sorted(times) != times:
        raise ValueError("elapsed time")
    for i, p in enumerate(rows, 1):
        value = p["prediction"]
        if (
            p["id"] != i
            or not re.fullmatch("[0-9a-f]{64}", p["digest"])
            or type(p["tokens"]) is not int
            or not 0 <= p["tokens"] <= 4096
            or value is not None
            and (type(value) is not int or not 0 <= value <= 999)
        ):
            raise ValueError(f"invalid prediction record {i}")
    solved = np.array(
        [p["prediction"] == answer for p, answer in zip(rows, gold)], dtype=int
    )
    return solved, {
        "generation_s": times[-1] - times[0],
        "peak_bytes": end["peak_bytes"],
        "at_cap": sum(p["tokens"] == 4096 for p in rows),
        "invalid_at_cap": sum(
            p["tokens"] == 4096 and p["prediction"] is None for p in rows
        ),
    }


def compare(receipts, gold):
    outcomes, diagnostics = {}, {}
    for records in receipts:
        solved, info = audit(records, gold)
        name = records[0]["combo"]
        if name in outcomes:
            raise ValueError("duplicate combo")
        outcomes[name], diagnostics[name] = solved, info
    draws = np.random.default_rng(42).integers(30, size=(10000, 30))
    return {
        "diagnostics": diagnostics,
        "paired": {
            f"{name} minus {parent}": paired(solved, outcomes[parent], draws)
            for name, solved in outcomes.items()
            for parent in ("III", "TTT")
            if parent in outcomes and name != parent
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    receipts = [
        [json.loads(line) for line in path.read_text().splitlines()]
        for path in args.receipts
    ]
    print(
        json.dumps(
            compare(receipts, [r["answer"] for r in dataset(args.data)]), indent=2
        )
    )
