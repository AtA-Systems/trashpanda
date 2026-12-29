"""Independent two-module panel, original answers only. Grade privately in WASI."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import ms8_dosegen as gen
from . import ms8_holdout_a, ms8_holdout_b


def panel():
    issues = (*ms8_holdout_a.cases(), *ms8_holdout_b.cases())
    if len(issues) != 24 or len({c.key for c in issues}) != 24:
        raise ValueError("panel")
    return [(c, s) for c in issues for s in ("plain", "negative")]


def receipt(path):
    with patch.object(gen, "panel", panel):
        result = gen.receipt(path, "stock")
    result["private_sha256"] = gen.repair.digest(
        Path(path).read_bytes().decode("utf-8")
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grade", type=Path)
    args = parser.parse_args()
    if args.grade is None:
        with patch.object(gen, "panel", panel):
            gen.run("stock")
        return
    result = receipt(args.grade)
    if result != receipt(args.grade):
        raise ValueError("grading mismatch")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
