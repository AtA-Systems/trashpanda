"""Matched sparse controls using the frozen 062 training and archive format."""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from . import ms8_train62 as base
from .ms8_train62 import (
    BASE,
    BOUNDARIES,
    COUNT,
    LR,
    MASK,
    MATRIX,
    SIZE,
    Pruner,
    assistant_loss,
    audit,
    fingerprint,
    fixed,
    layout,
    old,
    pack,
    pairs,
    restore,
    scalar,
    sha,
    summarize,
)

ARMS = ("b", "c", "d")
SEED = 6601
RANDOM_MASK = "544cec2ca0de5da7a2916cb2009e3c4691a2f3a80920373d35f921b521f501e6"
RANDOM_ORIGINAL = "e0af0c263f5fc4f00abedb035d79399376cdcb202e9f103dd30a1d0a7873d3a0"
RECLAIMED_ORIGINAL = "be2227c288aab4f58879ac7aadc43e20472286728c7d913e3b0c7c0de2cdd3be"


def plan(arm):
    if arm not in ARMS:
        raise ValueError("arm")
    spec = base.plan()
    return {
        **spec,
        "arm": arm,
        "selection": spec["selection"] if arm == "c" else RANDOM_MASK,
        "mask_seed": None if arm == "c" else SEED,
        "initialization": "positive-zero" if arm == "b" else "stock",
        "original_sha256": RECLAIMED_ORIGINAL if arm == "c" else RANDOM_ORIGINAL,
    }


def sample(counts):
    """Draw once in matrix order, without replacement within each matrix."""
    if len(counts) != 72 or sum(counts) != SIZE or min(counts) < 1:
        raise ValueError("invalid allocation")
    rng = random.Random(SEED)
    result = []
    for i, n in enumerate(counts):
        chosen = set()
        while len(chosen) < n:
            x = rng.getrandbits(23)
            if x < MATRIX:
                chosen.add(x)
        result.extend(i * MATRIX + j for j in sorted(chosen))
    return torch.tensor(result, dtype=torch.long)


def mask(arm, folder=MASK):
    spec = plan(arm)
    reference = fixed.mask(folder)
    ids = (
        reference if arm == "c" else sample([n for (n,) in layout(reference).values()])
    )
    if base.editor_spec(ids)[1] != spec["selection"] or layout(ids) != layout(
        reference
    ):
        raise ValueError("mask drift")
    return ids


def value_sha(state):
    return sha(
        b"".join(v["value"].numpy().tobytes() for v in state["records"].values())
    )


def run(directory, checkpoint, arm, mask_folder=MASK):
    import transformers

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in old.small.gen.GPUS
    ):
        raise RuntimeError("one T4")
    start = time.monotonic()
    examples = pairs()
    spec = plan(arm)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = old.small.load("fp32")
    model.eval()
    model.requires_grad_(False)
    if (str(torch.__version__), torch.version.cuda, transformers.__version__) != (
        "2.14.1+cu130",
        "13.0",
        "4.57.6",
    ):
        raise ValueError("runtime drift")
    ids = mask(arm, mask_folder)
    pruner = Pruner(model)
    if pruner.layout() != [[k[1], MATRIX] for k in layout(ids)]:
        raise ValueError("projection layout")
    stock = assistant_loss(model, tok, *examples[0])
    if stock != 0.30685240030288696:
        raise ValueError("056 stock loss drift")
    original = pruner.zero(ids)
    if pruner.audit(ids, original) != BASE:
        raise ValueError("initial identity")
    if sha(original.numpy().tobytes()) != spec["original_sha256"]:
        raise ValueError("original values")
    if arm != "b":
        pruner.restore(ids, original)
    masked = assistant_loss(model, tok, *examples[0])
    history = []
    receipts = {}
    last = 0
    update_s = 0.0
    with scalar.ScalarEdit(
        model,
        ids,
        base_id=old.small.REV,
        lr=LR,
        stock_sha256=spec["original_sha256"]
        if spec["initialization"] == "stock"
        else None,
    ) as edit:
        initial = edit.state_dict()
        if (
            sum(audit(model, ids, original, initial)[1]) != (0 if arm == "b" else SIZE)
            or (
                arm != "b"
                and (masked != stock or value_sha(initial) != spec["original_sha256"])
            )
            or assistant_loss(model, tok, *examples[0]) != masked
        ):
            raise ValueError("base identity")
        for step, pair in enumerate(examples, 1):
            before = time.monotonic()
            loss = assistant_loss(model, tok, *pair, backward=True)
            if step == 1 and masked != loss:
                raise ValueError("first loss")
            edit.step(max_grad_norm=1.0)
            torch.cuda.synchronize()
            update_s += time.monotonic() - before
            history.append(loss)
            if step % 128 == 0 or step in BOUNDARIES:
                print(
                    f"{step}/{COUNT} updates; {update_s:.2f} update seconds",
                    file=sys.stderr,
                    flush=True,
                )
            if step not in BOUNDARIES:
                continue
            state = edit.state_dict()
            base, changed = audit(model, ids, original, state)
            if (
                base != BASE
                or min(changed) < 1
                or value_sha(state) == spec["original_sha256"]
            ):
                raise ValueError("frozen coordinates")
            folder = directory / str(step)
            folder.mkdir()
            parts = []
            for i, shard in enumerate(pack(state, spec, history, ids)):
                path = folder / f"part{i}.pt"
                with path.open("xb") as f:
                    torch.save(shard, f)
                data = checkpoint(path)
                if data != path.read_bytes():
                    raise ValueError("round trip")
                parts.append(data)
            recovered, hist = restore(parts, spec, step, ids)
            digest = fingerprint(state)
            if fingerprint(recovered) != digest or history != hist:
                raise ValueError("resume")
            edit.load_state_dict(recovered)
            if fingerprint(edit.state_dict()) != digest:
                raise ValueError("optimizer")
            receipts[str(step)] = {
                **summarize(history, last),
                "base": base,
                "changed": changed,
                "selected_sha256": value_sha(state),
                "parts": [sha(p) for p in parts],
                "state": digest,
                "update_s": update_s,
                "elapsed_s": time.monotonic() - start,
            }
            last = step
            print(f"{step} boundary restored {digest}", file=sys.stderr, flush=True)
    return {
        "plan": spec,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "stock_first": stock,
        "masked_first": masked,
        "records": receipts,
        "peak": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
    }


def verify(folder, arm, mask_folder=MASK):
    result = json.loads((folder / "result.json").read_bytes())
    spec = plan(arm)
    pairs()
    ids = mask(arm, mask_folder)
    if (
        result["plan"] != spec
        or (result["torch"], result["cuda"], result["transformers"])
        != ("2.14.1+cu130", "13.0", "4.57.6")
        or (arm != "b" and result["masked_first"] != result["stock_first"])
        or result["gpu"] not in old.small.gen.GPUS
        or set(result["records"]) != set(map(str, BOUNDARIES))
    ):
        raise ValueError("plan")
    history = []
    for step in BOUNDARIES:
        r = result["records"][str(step)]
        parts = [(folder / str(step) / f"part{i}.pt").read_bytes() for i in range(4)]
        state, losses = restore(parts, spec, step, ids)
        if (
            fingerprint(state) != r["state"]
            or value_sha(state) != r["selected_sha256"]
            or r["selected_sha256"] == spec["original_sha256"]
            or r["parts"] != [sha(p) for p in parts]
            or history != losses[: len(history)]
            or losses[0] != result["masked_first"]
            or result["stock_first"] != 0.30685240030288696
        ):
            raise ValueError("boundary")
        if (
            r["changed"]
            != [int(torch.count_nonzero(v["value"])) for v in state["records"].values()]
            or r["base"] != BASE
            or len(r["changed"]) != len(state["records"])
            or not all(
                0 < x <= math.prod(shape)
                for x, shape in zip(r["changed"], layout(ids).values(), strict=True)
            )
        ):
            raise ValueError("identity")
        if any(r[k] != v for k, v in summarize(losses, len(history)).items()):
            raise ValueError("summary")
        history = losses
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mask", type=Path, default=MASK)
    args = parser.parse_args()
    print(
        json.dumps(verify(args.folder, args.arm, args.mask), indent=2, allow_nan=False)
    )
