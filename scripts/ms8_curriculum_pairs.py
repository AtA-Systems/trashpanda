"""Compare complete sanitized 046/048/049 receipts at issue level."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import ms8_curriculum as study

STOCK_SHA = "5adc34c4bbc5e886fd94b4248bf646c89cde0aeada92ee2d450dc1a7bf13e93d"


def checked(arm, receipt):
    head = receipt["header"]
    if arm == "stock":
        expected = study.gen.deployment("stock", None)
    else:
        with study.adapter():
            expected = study.gen.deployment(arm, study.pin(arm))
    if head["deployment"] != expected or head["prompt_sha256"] != study.INPUTS:
        raise ValueError("deployment or token stream")
    passed = {case.key for case, _ in study.holdout.panel()}
    for (case, style), row in zip(
        study.holdout.panel(), receipt["records"], strict=True
    ):
        if {k: v for k, v in row.items() if k != "first"} != study.gen._identity(
            case, style
        ):
            raise ValueError("issue order or prompt")
        verdict = row["first"]
        if verdict["public"] != "pass" and verdict["public"] != verdict["full"]:
            raise ValueError("inconsistent public failure")
        if verdict["full"] != "pass":
            passed.discard(case.key)
    if sorted(passed) != receipt["both"]:
        raise ValueError("paired count")
    return passed


def compare(left, right):
    a = checked(*left)
    b = checked(*right)
    wins, losses = sorted(a - b), sorted(b - a)
    n = len(wins) + len(losses)
    tail = sum(math.comb(n, i) for i in range(min(len(wins), len(losses)) + 1))
    return {
        "left": left[0],
        "right": right[0],
        "wins": wins,
        "losses": losses,
        "ties": 24 - n,
        "exact_two_sided": min(1.0, 2 * tail / 2**n),
        "identical_answers": sum(
            x["first"]["sha256"] == y["first"]["sha256"]
            for x, y in zip(left[1]["records"], right[1]["records"], strict=True)
        ),
    }


def load(arm):
    number = {"stock": "046", "copied-repeat": "048"}.get(arm, "049")
    data = Path(f"reports/cognition/COG-EXP-{number}-{arm}.json").read_bytes()
    if arm == "stock" and hashlib.sha256(data).hexdigest() != STOCK_SHA:
        raise ValueError("stock receipt")
    return arm, json.loads(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("left", choices=study.ARMS)
    parser.add_argument("right", choices=("stock", *study.ARMS))
    args = parser.parse_args()
    print(json.dumps(compare(load(args.left), load(args.right)), indent=2))
