"""Eight fixed passes over the 032 training panel; no new channel selection."""

import json
import math
from pathlib import Path

from . import ms8_specialize as specialize

ARMS = (*specialize.ARMS, "copied")
# Final training bundle receipts in reports/cognition/COG-EXP-032-{arm}.json.
PINS = {
    "target": "bad5b72efd4e8dd3a0ec2f4f1405da5b65dab41865a63a4a65ba6737dcf36e13",
    "random": "f6eb97684307b47c443c72e013ce2582cd2f0c3515ed11cb58f5de7fa6fb7750",
    "lora": "5ede57bc082d8da9debebb5a4a3f563b78f034af802350feba9820d6ed1959cc",
}
MEASURE = (64, 128, 256, 512)
SIZES = {"train": 64, "validation": 24, "off_task": 9}


def plan(arm):
    parent = "target" if arm == "copied" else arm
    spec = specialize.plan(parent)
    for name in ("dose", "dosecases", "large"):
        path = Path(__file__).with_name(f"ms8_{name}.py")
        spec["sources"][name] = specialize.digest(path.read_bytes())
    return dict(spec, arm=arm, steps=512, parent_arm=parent, parent_sha=PINS[parent])


def _shapes(arm):
    if arm != "lora":
        return {"gate": (37, 5120), "up": (37, 5120), "down": (5120, 37)}
    shapes = {}
    for name in ("gate", "up", "down"):
        width, height = (13824, 5120) if name == "down" else (5120, 13824)
        shapes[name + ".a"] = (10, width)
        shapes[name + ".b"] = (height, 10)
    return shapes


def restore(path, sha, spec):
    """Reuse 032 CPU digest, plan, budget, FP32, finiteness and moment checks."""
    arm = spec["arm"]
    if spec != plan(arm):
        raise ValueError("plan")
    state = specialize.restore(path, sha, spec)
    step = state["step"]
    if not isinstance(step, int) or step % 64 or (step == 64 and arm != "copied"):
        raise ValueError("boundary")
    shapes = _shapes(arm)
    opt = state["optimizer"]
    group = opt["param_groups"][0]
    if (
        list(state["train"]) != list(shapes)
        or group["params"] != list(range(len(shapes)))
        or group["weight_decay"] != 0.01
        or group["foreach"] is not False
        or group["betas"] != (0.9, 0.999)
        or group["eps"] != 1e-8
        or any(
            group.get(k)
            for k in ("amsgrad", "maximize", "capturable", "differentiable", "fused")
        )
    ):
        raise ValueError("train or optimizer identity")
    for i, (name, shape) in enumerate(shapes.items()):
        if (
            state["train"][name].shape != shape
            or opt["state"][i]["exp_avg"].shape != shape
        ):
            raise ValueError("parameter shape")
    diagnostics = state["diagnostics"]
    if set(diagnostics) != {"stock", "initial", *(s for s in MEASURE if s <= step)}:
        raise ValueError("diagnostic schedule")
    for panel in diagnostics.values():
        if panel.keys() != SIZES.keys() or any(
            len(panel[k]) != n or not all(math.isfinite(x) and x >= 0 for x in panel[k])
            for k, n in SIZES.items()
        ):
            raise ValueError("diagnostic panel")
    if arm != "copied" and diagnostics[64] != diagnostics["initial"]:
        raise ValueError("starting diagnostic")
    return state


def _copy_nf4(module):
    """Unpack one frozen projection at a time; copy only into replacement storage."""
    import bitsandbytes as bnb
    import torch

    with torch.no_grad():
        for name, axis in (("gate", 0), ("up", 0), ("down", 1)):
            proj = getattr(module.base, name + "_proj")
            weight = proj.weight
            quant = getattr(weight, "quant_state", None)
            if (
                weight.requires_grad
                or weight.dtype != torch.uint8
                or getattr(quant, "quant_type", None) != "nf4"
            ):
                raise ValueError("expected frozen NF4")
            dense = bnb.functional.dequantize_4bit(weight.data, quant)
            if (
                dense.shape != (proj.out_features, proj.in_features)
                or dense.dtype != torch.float16
            ):
                raise ValueError("NF4 layout")
            selected = dense.index_select(axis, module.indices).float()
            del dense
            dest = getattr(module, name)
            if selected.shape != dest.shape or not torch.isfinite(selected).all():
                raise ValueError("NF4 selection")
            dest.copy_(selected)


def _cache(model, tok):
    import torch

    from . import ms8_dosecases, ms8_traincases
    from .ms8_repair import request

    def pairs(cases):
        return [
            (request(c, style), ms8_traincases.answer(c))
            for c in cases
            for style in ("plain", "negative")
        ]

    prior = pairs(ms8_traincases.cases())
    valid = pairs(ms8_dosecases.cases())
    all_pairs = prior + valid + list(specialize.PROBE)
    if (
        len(prior) != 72
        or len(valid) != 24
        or len({q for q, _ in all_pairs}) != len(all_pairs)
    ):
        raise ValueError("panel")

    def extract(pair):
        x, y = specialize.features(model, tok, *pair)
        if any(t.dtype != torch.float16 or t.requires_grad for t in x):
            raise ValueError("expected frozen FP16 features")
        return x, y

    return {
        "train": list(map(extract, prior[:64])),
        "validation": list(map(extract, valid)),
        "off_task": list(map(extract, specialize.PROBE)),
    }


def fit(
    directory,
    spec,
    parent,
    parent_sha,
    checkpoint=None,
    stop_after=None,
    resume=None,
    sha=None,
):
    import torch

    from .ms8_large import load
    from .ms8_recycle import Intervention, loss

    arm = spec["arm"]
    if (
        spec != plan(arm)
        or parent_sha != spec["parent_sha"]
        or (resume is None) != (sha is None)
    ):
        raise ValueError("fit identity")
    source = specialize.restore(parent, parent_sha, specialize.plan(spec["parent_arm"]))
    if source["step"] != 64:
        raise ValueError("parent step")
    idx = source["indices"]
    saved = None if arm == "copied" else source
    if resume is not None:
        saved = restore(resume, sha, spec)
        if saved["indices"] != idx or (
            arm != "copied" and saved["loss"][:64] != source["loss"]
        ):
            raise ValueError("parent mismatch")
    start = 0 if saved is None else saved["step"]
    end = spec["steps"] if stop_after is None else stop_after
    if not isinstance(end, int) or not start < end <= spec["steps"] or end % 64:
        raise ValueError("boundary")

    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model, tok = load("C14")
    model.requires_grad_(False)
    base = model.model.layers[47].mlp
    norm, head = model.model.norm, model.lm_head
    module = Intervention(base, spec["parent_arm"], indices=idx, seed=42)
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=0.01, foreach=False)
    history = []
    if saved is None:
        _copy_nf4(module)
    else:
        module.restore_train_state(saved["train"])
        opt.load_state_dict(saved["optimizer"])
        history = list(saved["loss"])

    cache = _cache(model, tok)

    def measure(which):
        return {
            key: [loss(which, x, norm, head, y).item() for x, y in panel]
            for key, panel in cache.items()
        }

    if resume is None:
        diagnostics = {"stock": measure(base), "initial": measure(module)}
        if start == 64:
            diagnostics[64] = diagnostics["initial"]
    else:
        diagnostics = saved["diagnostics"]

    for epoch in range(start // 64, end // 64):
        for i in specialize.order(seed=42 + epoch):
            x, y = cache["train"][i]
            opt.zero_grad(set_to_none=True)
            ce = loss(module, x, norm, head, y, backward=True).item()
            if not math.isfinite(ce):
                raise ValueError("loss")
            torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
            history.append(ce)
        step = len(history)
        if step in MEASURE:
            diagnostics[step] = measure(module)
        state = {
            "plan": spec,
            "step": step,
            "indices": idx,
            "train": module.train_state(),
            "optimizer": opt.state_dict(),
            "loss": history,
            "diagnostics": diagnostics,
        }
        data = specialize.encode(state)
        path = Path(directory) / f"step-{step}.pt"
        with path.open("xb") as f:
            f.write(data)
        receipt = {
            "path": str(path),
            "bytes": len(data),
            "sha256": specialize.digest(data),
            "step": step,
        }
        restore(path, receipt["sha256"], spec)
        print(
            json.dumps({"step": step, "ce": ce, "sha256": receipt["sha256"]}),
            flush=True,
        )
        if checkpoint is not None:
            checkpoint(receipt)
