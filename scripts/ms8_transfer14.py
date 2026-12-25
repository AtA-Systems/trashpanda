"""Fresh paired maintenance evaluation of the frozen COG-EXP-032 checkpoints."""

import argparse
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path

from . import ms8_repair as repair
from .ms8_fresh import cases

ARMS = ("stock", "target", "random", "lora", "mask-target", "mask-random")


def panel():
    return [(c, s) for c in cases() for s in ("plain", "negative")]


@contextmanager
def fresh_panel():
    # Single-process CLI: preserve the exact hashed training source for restore.
    old = repair.panel
    repair.panel = panel
    try:
        yield
    finally:
        repair.panel = old


def paired(left, right):
    """Compare sets of issue keys passing both wordings on the full panel."""
    keys = {c.key for c in cases()}
    if not (left | right) <= keys:
        raise ValueError("unknown issue")
    wins, losses = sorted(left - right), sorted(right - left)
    n = len(wins) + len(losses)
    tail = sum(math.comb(n, k) for k in range(min(len(wins), len(losses)) + 1))
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(keys) - n,
        "p": min(1.0, 2 * tail / 2**n),
    }


def checkpoint(arm, path, sha):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "stock":
        if path is not None or sha is not None:
            raise ValueError("no stock checkpoint")
        return None
    if not path or not sha:
        raise ValueError("checkpoint and pin required")
    from .ms8_specialize import plan, restore

    state = restore(path, sha, plan(arm.removeprefix("mask-")))
    if state["step"] != 64:
        raise ValueError("not final checkpoint")
    return state


def load(arm, path, sha):
    import torch

    from .ms8_large import load as base_load
    from .ms8_recycle import Intervention

    state = checkpoint(arm, path, sha)
    model, tok = base_load("C14")
    if state is not None:
        layer = model.model.layers[47]
        mode = "ablate" if arm.startswith("mask-") else arm
        mlp = Intervention(layer.mlp, mode, indices=state["indices"], seed=42)
        if mode != "ablate":
            mlp.restore_train_state(state["train"])
        layer.mlp = mlp.eval().requires_grad_(False)
        del state
    if not torch.isfinite(
        model(**tok("A short test", return_tensors="pt").to("cuda")).logits
    ).all():
        raise ValueError("nonfinite probe")
    ids = [
        tok.apply_chat_template(
            repair.messages(c, s), tokenize=True, add_generation_prompt=True
        )
        for c, s in panel()
    ]
    print(
        "TRANSFER "
        + json.dumps(
            {
                "arm": arm,
                "sha256": sha,
                "prompt_sha256": repair.digest(json.dumps(ids)),
                "resident_bytes": torch.cuda.memory_allocated(),
                "load_peak_bytes": torch.cuda.max_memory_allocated(),
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    return model, tok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--grade", type=Path)
    group.add_argument("--score", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    with fresh_panel():
        if args.arm:
            repair.run(
                args.arm, loader=lambda arm: load(arm, args.checkpoint, args.sha)
            )
        else:
            repair.process(args.grade or args.score, bool(args.grade), arms=ARMS)
