"""Matched step-256 first-answer evaluation on the frozen 046 panel."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import ms8_dose as repeated
from . import ms8_dosegen as gen
from . import ms8_holdout as holdout
from . import ms8_wide as diverse

ARMS = {
    f"{mode}-{data}": (mode, 256)
    for mode in ("copied", "lora")
    for data in ("repeat", "wide")
}
INPUTS = "6036f01bc268ba563335fbb3718d27b82faac72d2c3e5151f4dad04e5384c73b"


def pin(arm):
    mode, _ = ARMS[arm]
    study = "047" if arm.endswith("-wide") else "042"
    r = json.loads(Path(f"reports/cognition/COG-EXP-{study}-{mode}.json").read_bytes())
    if r["arm"] != mode:
        raise ValueError("arm")
    (bundle,) = [b for b in r["phases"]["train"]["bundles"] if b["step"] == 256]
    return bundle["sha256"]


def checkpoint(arm, path, sha):
    if sha != pin(arm):
        raise ValueError("checkpoint pin")
    source = diverse if arm.endswith("-wide") else repeated
    mode, _ = ARMS[arm]
    state = source.restore(path, sha, source.plan(mode))
    if state["step"] != 256:
        raise ValueError("step")
    return state


@contextmanager
def adapter():
    with patch.multiple(
        gen,
        ARMS=tuple(ARMS),
        ENDPOINTS=ARMS,
        panel=holdout.panel,
        checkpoint=checkpoint,
    ):
        yield


def grade(arm, path):
    with adapter():
        result = gen.receipt(path, arm, pin(arm), prompt_sha256=INPUTS)
    result["private_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--grade", type=Path)
    g.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if args.grade:
        result = grade(args.arm, args.grade)
        if result != grade(args.arm, args.grade):
            raise ValueError("replay")
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        with adapter():
            gen.run(args.arm, args.checkpoint, pin(args.arm))


if __name__ == "__main__":
    main()
