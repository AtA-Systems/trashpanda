"""COG-EXP-047: branch at 64, train once on 192 new maintenance prompts."""

import json
import math
import random
from pathlib import Path

from . import ms8_dose as dose
from . import ms8_specialize as specialize
from . import ms8_traincases, ms8_wide_a, ms8_wide_b, ms8_wide_c, ms8_wide_d
from .ms8_repair import request

PINS = {
    "copied": "e39bc9b391b851ea2565b7d9cabc4a2330d800f6854e302a76040fad6b1d06db",
    "lora": dose.PINS["lora"],
}


def cases():
    pool = tuple(
        c for m in (ms8_wide_a, ms8_wide_b, ms8_wide_c, ms8_wide_d) for c in m.cases()
    )
    if len(pool) != 96 or len({c.key for c in pool}) != 96:
        raise ValueError("panel")
    return pool


def pairs():
    items = [
        (request(c, s), ms8_traincases.answer(c))
        for c in cases()
        for s in ("plain", "negative")
    ]
    if len({q for q, _ in items}) != 192:
        raise ValueError("duplicate")
    random.Random(42).shuffle(items)
    return items


def plan(arm):
    if arm not in PINS:
        raise ValueError("arm")
    spec = dose.plan(arm)
    for name in ("wide", "wide_a", "wide_b", "wide_c", "wide_d"):
        spec["sources"][name] = specialize.digest(
            Path(__file__).with_name(f"ms8_{name}.py").read_bytes()
        )
    return dict(
        spec,
        steps=256,
        parent_sha=PINS[arm],
        order_sha=specialize.digest(json.dumps(pairs()).encode()),
    )


def parent(path, spec):
    arm = spec["arm"]
    if spec != plan(arm):
        raise ValueError("plan")
    src = dose if arm == "copied" else specialize
    state = src.restore(path, PINS[arm], src.plan(arm))
    if state["step"] != 64:
        raise ValueError("parent")
    return state


def restore(path, sha, spec):
    if spec != plan(spec["arm"]):
        raise ValueError("plan")
    state = specialize.restore(path, sha, spec)
    step = state["step"]
    if step not in (128, 192, 256):
        raise ValueError("step")
    shapes = dose._shapes(spec["arm"])
    if list(state["train"]) != list(shapes):
        raise ValueError("order")
    opt = state["optimizer"]
    g = opt["param_groups"][0]
    if (
        g["params"] != list(range(len(shapes)))
        or g["weight_decay"] != 0.01
        or g["foreach"] is not False
        or g["betas"] != (0.9, 0.999)
        or g["eps"] != 1e-8
    ):
        raise ValueError("optimizer")
    for i, (k, shape) in enumerate(shapes.items()):
        if (
            state["train"][k].shape != shape
            or opt["state"][i]["exp_avg"].shape != shape
        ):
            raise ValueError("shape")
    diag = state["diagnostics"]
    if (
        set(diag) != {"stock", "initial", 64, 128, *([256] if step == 256 else [])}
        or diag["initial"] != diag[64]
    ):
        raise ValueError("diagnostics")
    for panel in diag.values():
        if set(panel) != set(dose.SIZES) or any(
            len(panel[k]) != n or not all(math.isfinite(x) and x >= 0 for x in panel[k])
            for k, n in dose.SIZES.items()
        ):
            raise ValueError("measurements")
    if len(state["lengths"]) != step - 64 or not all(
        2 <= t <= n <= 1024 for n, t in state["lengths"]
    ):
        raise ValueError("lengths")
    return state


def fit(directory, spec, parent_path, parent_sha, checkpoint=None):
    import torch

    from .ms8_large import load
    from .ms8_recycle import Intervention, loss

    if parent_sha != spec["parent_sha"]:
        raise ValueError("pin")
    old = parent(parent_path, spec)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model, tok = load("C14")
    model.requires_grad_(False)
    base = model.model.layers[47].mlp
    norm, head = model.model.norm, model.lm_head
    module = Intervention(base, spec["parent_arm"], indices=old["indices"], seed=42)
    module.restore_train_state(old["train"])
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=0.01, foreach=False)
    opt.load_state_dict(old["optimizer"])
    history = list(old["loss"])
    lengths = []
    cache = dose._cache(model, tok)

    def measure(which):
        return {
            k: [loss(which, x, norm, head, y).item() for x, y in panel]
            for k, panel in cache.items()
        }

    diagnostics = {"stock": measure(base), "initial": measure(module)}
    diagnostics[64] = diagnostics["initial"]
    for question, answer in pairs():
        x, y = specialize.features(model, tok, question, answer)
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
        )
        lengths.append((len(prefix) + len(y) - 1, len(y)))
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
        if step % 64:
            continue
        if step in (128, 256):
            diagnostics[step] = measure(module)
        state = {
            "plan": spec,
            "step": step,
            "indices": old["indices"],
            "train": module.train_state(),
            "optimizer": opt.state_dict(),
            "loss": history,
            "diagnostics": diagnostics,
            "lengths": lengths,
        }
        data = specialize.encode(state)
        path = Path(directory) / f"step-{step}.pt"
        with path.open("xb") as f:
            f.write(data)
        sha = specialize.digest(data)
        restore(path, sha, spec)
        print(json.dumps({"step": step, "ce": ce, "sha256": sha}), flush=True)
        if checkpoint is not None:
            checkpoint(
                {"path": str(path), "bytes": len(data), "sha256": sha, "step": step}
            )
