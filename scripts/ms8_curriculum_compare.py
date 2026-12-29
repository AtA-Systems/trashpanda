"""Compare the two fixed curricula; keep 049's standalone receipt loader frozen."""

import argparse
import json
from pathlib import Path

from . import ms8_curriculum_pairs as pairs

NEW = ("lora-repeat", "copied-wide")
METHODS = ("lora", "copied")


def load(arm):
    if arm in NEW:
        path = Path(f"reports/cognition/COG-EXP-050-{arm}.json")
        return arm, json.loads(path.read_bytes())
    if arm not in ("stock", "lora-wide", "copied-repeat"):
        raise ValueError("unknown endpoint")
    return pairs.load(arm)


def contrast(method):
    if method not in METHODS:
        raise ValueError("unknown method")
    wide = load(f"{method}-wide")
    repeat = load(f"{method}-repeat")
    result = pairs.compare(wide, repeat)
    result["positive_signal"] = (
        len(result["wins"]) > len(result["losses"])
        and result["exact_two_sided"] < 0.025
    )
    result["individual_full_delta"] = sum(
        int(a["first"]["full"] == "pass") - int(b["first"]["full"] == "pass")
        for a, b in zip(wide[1]["records"], repeat[1]["records"], strict=True)
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    print(json.dumps(contrast(args.method), indent=2))
