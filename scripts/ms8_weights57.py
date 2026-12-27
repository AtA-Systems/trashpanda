"""Apply one 057 arm to a fresh FP32 model without installing training hooks."""

import json
from pathlib import Path

import torch

from . import ms8_train56 as train

REPORT = Path("reports/cognition/COG-EXP-056-refined.json")
FINAL = Path("runs/tp8-train-056/refined/26614")


def _trained():
    report = json.loads(REPORT.read_bytes())
    plan = train.plan()
    receipt = report["records"][str(train.COUNT)]
    if report["plan"] != plan or receipt["base"] != train.BASE:
        raise ValueError("056 plan or base")
    parts = [(FINAL / f"part{i}.pt").read_bytes() for i in range(4)]
    if [train.sha(p) for p in parts] != receipt["parts"]:
        raise ValueError("056 part hashes")
    state, losses = train.restore(parts, plan, train.COUNT)
    digest = train.fingerprint(state)
    if digest != receipt["state"] or train.sha(json.dumps(losses).encode()) != receipt["history_sha"]:
        raise ValueError("056 state or history")
    return state, digest, receipt["changed"]


def _scramble(initial):
    rng = torch.Generator(device="cpu").manual_seed(5701)
    records = {}
    for key, record in initial["records"].items():
        flat = record["value"].flatten()
        shuffled = flat[torch.randperm(flat.numel(), device="cpu", generator=rng)]
        # Compare bit patterns, including signed zeros and repeated scalars.
        if not torch.equal(
            flat.view(torch.int32).sort().values, shuffled.view(torch.int32).sort().values
        ):
            raise ValueError("slice multiset")
        records[key] = {"value": shuffled.view_as(record["value"])}
    return {"records": records}


@torch.no_grad()
def apply(model, arm):
    """Modify only selected weights in place; return a JSON-safe physical-write audit."""
    if arm not in ("stock", "scramble", "trained"):
        raise ValueError("arm")
    slices = {}
    records = {}
    # 056 serializes in layer, gate/up/down, selected row, hidden coordinate order.
    for key, shape in train.old.shapes("refined").items():
        layer, name, rows = key
        weight = getattr(model.model.layers[layer].mlp, name).weight
        view = weight.T if name == "down_proj" else weight
        ids = torch.tensor(rows, device=view.device)
        value = view.index_select(0, ids).cpu()
        if value.dtype != torch.float32 or value.shape != shape:
            raise ValueError("FP32 slice layout")
        slices[key] = view, ids
        records[key] = {"value": value}
    initial = {"records": records}
    base, changed = train.audit(model, initial, initial)
    if base != train.BASE or changed != [0] * 66:
        raise ValueError("stock identity")

    digest = None
    current = initial
    if arm == "scramble":
        current = _scramble(initial)
    elif arm == "trained":
        current, digest, expected = _trained()
        counts = [
            int((records[k]["value"] != current["records"][k]["value"]).sum())
            for k in slices
        ]
        if counts != expected or min(counts) < 1:
            raise ValueError("056 changed counts")

    values = [current["records"][k]["value"] for k in slices]
    if arm != "stock":
        for (view, ids), value in zip(slices.values(), values, strict=True):
            view.index_copy_(0, ids, value.to(view.device))
        base, changed = train.audit(model, initial, current)
        if base != train.BASE or (arm == "trained" and changed != expected):
            raise ValueError("frozen identity or changed counts")
    return {
        "base": base,
        "changed": changed,
        "selected_sha256": train.sha(torch.cat(values).numpy().tobytes()),
        "state": digest,
    }
