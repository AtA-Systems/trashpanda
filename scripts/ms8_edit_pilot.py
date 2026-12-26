"""Four update engineering pilot. Never use these endpoints as trained arms."""

import argparse
import hashlib
import io
import json
import math
import time
from pathlib import Path

import torch

from . import ms8_repair as repair
from . import ms8_small as small
from . import ms8_traincases as fixtures
from .ms8_dense_edit import DenseEdit
from .ms8_salient import assistant_loss

PIN = "74bf2d50fd6f908d825b89ef3fd20852c2d35537e9e8d99fc00611467941acc6"
LR = 0.00005
SHAPE = (24, 896, 4864)
NAMES = ("gate_proj", "up_proj", "down_proj")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selection():
    data = Path("reports/cognition/COG-EXP-052-paired.json").read_bytes()
    if sha(data) != PIN:
        raise ValueError("selection pin")
    return dict(enumerate(json.loads(data)["selection"]["target"]))


def examples():
    return [
        (repair.request(c, "plain"), fixtures.answer(c)) for c in fixtures.cases()[:4]
    ]


def plan():
    return {
        "model": small.MODEL,
        "revision": small.REV,
        "selection": PIN,
        "arm": "target",
        "seed": 42,
        "lr": LR,
        "weight_decay": 0.01,
        "clip": 1.0,
        "steps": 4,
        "resume": 2,
        "data": sha(json.dumps(examples()).encode()),
    }


def fingerprint(state):
    h = hashlib.sha256()
    h.update(repr((state["version"], state["spec"])).encode())
    for key, record in sorted(state["records"].items()):
        h.update(repr(key).encode())
        for name, t in sorted(record.items()):
            h.update(repr((name, t.dtype, tuple(t.shape))).encode())
            h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def audit(model, initial, current):
    """Check physical writes; hash all weights with selected coordinates restored in scratch space."""
    edits = {}
    for key, part in initial["records"].items():
        i, name, rows = key
        edits[id(getattr(model.model.layers[i].mlp, name).weight)] = (
            rows,
            name == "down_proj",
            part["value"],
            current["records"][key]["value"],
        )
    h = hashlib.sha256()
    changed = []
    for name, param in model.named_parameters():
        cpu = param.detach().to("cpu", copy=True)
        if id(param) in edits:
            rows, down, old, new = edits.pop(id(param))
            view = cpu.T if down else cpu
            ids = torch.tensor(rows)
            if not torch.equal(
                view.index_select(0, ids).view(torch.int32), new.view(torch.int32)
            ):
                raise ValueError("write mismatch")
            changed.append(int((old != new).sum()))
            view.index_copy_(0, ids, old)
        h.update(name.encode())
        h.update(memoryview(cpu.contiguous().numpy()))
    if edits:
        raise ValueError("missing projection")
    return h.hexdigest(), changed


def dense_reference(model, tok, pair, indices):
    weights = {
        (i, name): getattr(model.model.layers[i].mlp, name).weight
        for i in indices
        for name in NAMES
    }
    model.requires_grad_(False)
    try:
        for p in weights.values():
            p.requires_grad_(True)
        loss = assistant_loss(model, tok, *pair, backward=True)
        refs = []
        for (i, name), p in weights.items():
            grad = p.grad.T if name == "down_proj" else p.grad
            refs.append(
                grad.index_select(0, torch.tensor(indices[i], device=grad.device)).cpu()
            )
        return loss, refs
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)


def check_grad(editor, refs):
    errors = []
    for p, want in zip(editor.masters, refs, strict=True):
        got = p.grad.cpu()
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-6)
        if not want.isfinite().all() or not want.count_nonzero():
            raise ValueError("invalid gradient")
        errors.append(float((got - want).abs().max()))
    return errors


def pack(state, losses, index):
    return {
        "plan": plan(),
        "part": index,
        "losses": losses[:2],
        "state": {
            **state,
            "records": {
                k: v for k, v in state["records"].items() if k[0] // 6 == index
            },
        },
    }


def unpack(parts):
    if len(parts) != 4:
        raise ValueError("missing part")
    records = {}
    indices = selection()
    spec = (small.REV, SHAPE, LR, 0.01)
    for i, data in enumerate(parts):
        if not 0 < len(data) <= 10 * 2**20:
            raise ValueError("size")
        shard = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if i == 0:
            losses = shard["losses"]
        if (
            shard["part"] != i
            or shard["plan"] != plan()
            or losses != shard["losses"]
            or len(losses) != 2
            or not all(math.isfinite(x) and x >= 0 for x in losses)
        ):
            raise ValueError("metadata")
        state = shard["state"]
        keys = {
            (j, n, tuple(indices[j])) for j in range(i * 6, i * 6 + 6) for n in NAMES
        }
        if (
            state["spec"] != spec
            or state["version"] != 1
            or set(state["records"]) != keys
        ):
            raise ValueError("schema")
        for k, v in state["records"].items():
            if set(v) != {"value", "step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("fields")
            for name, x in v.items():
                if (
                    x.dtype != torch.float32
                    or x.shape != (() if name == "step" else (45, 896))
                    or not x.isfinite().all()
                ):
                    raise ValueError("buffer")
            if v["step"].item() != 2 or (v["exp_avg_sq"] < 0).any():
                raise ValueError("optimizer")
            records[k] = v
    return {"version": 1, "spec": spec, "records": records}, losses


def run(directory, checkpoint):
    import transformers

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in small.gen.GPUS
    ):
        raise RuntimeError("one T4")
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    indices = selection()
    pairs = examples()
    model, tok = small.load("fp32")
    model.eval()
    stock = assistant_loss(model, tok, *pairs[0])
    ref_loss, refs = dense_reference(model, tok, pairs[0], indices)
    with DenseEdit(model, indices, base_id=small.REV, lr=LR) as editor:
        initial = editor.state_dict()
        base, _ = audit(model, initial, initial)

        def step(pair):
            loss = assistant_loss(model, tok, *pair, backward=True)
            editor.step(max_grad_norm=1.0)
            return loss

        first = assistant_loss(model, tok, *pairs[0], backward=True)
        if stock != first or first != ref_loss:
            raise ValueError("zero edit")
        errors = check_grad(editor, refs)
        editor.step(max_grad_norm=1.0)
        losses = [first, step(pairs[1])]
        mid = editor.state_dict()
        parts = []
        for i in range(4):
            path = directory / f"part{i}.pt"
            with path.open("xb") as f:
                torch.save(pack(mid, losses, i), f)
            data = checkpoint(path)
            if data != path.read_bytes():
                raise ValueError("roundtrip")
            parts.append(data)
        restored, history = unpack(parts)
        if fingerprint(mid) != fingerprint(restored) or losses != history:
            raise ValueError("boundary")
        losses.extend(step(pair) for pair in pairs[2:])
        final = editor.state_dict()
        end, changed = audit(model, initial, final)
        if base != end or min(changed) <= 0:
            raise ValueError("freeze")
        editor.load_state_dict(initial)
        if audit(model, initial, editor.state_dict())[0] != base:
            raise ValueError("reset")
    with DenseEdit(model, indices, base_id=small.REV, lr=LR) as editor:
        editor.load_state_dict(restored)
        if fingerprint(editor.state_dict()) != fingerprint(mid):
            raise ValueError("restore")
        replay = history + [step(pair) for pair in pairs[2:]]
        resumed = editor.state_dict()
        end2, changed2 = audit(model, initial, resumed)
        if (
            losses != replay
            or changed != changed2
            or base != end2
            or fingerprint(final) != fingerprint(resumed)
        ):
            raise ValueError("restart")
    return {
        "plan": plan(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "stock": stock,
        "dense_loss": ref_loss,
        "errors": errors,
        "parts": [sha(x) for x in parts],
        "losses": losses,
        "replay": replay,
        "changed": changed,
        "base": [base, end, end2],
        "mid": fingerprint(mid),
        "final": [fingerprint(final), fingerprint(resumed)],
        "peak": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
    }


def verify(directory):
    r = json.loads((directory / "result.json").read_bytes())
    parts = [(directory / f"part{i}.pt").read_bytes() for i in range(4)]
    state, losses = unpack(parts)
    if (
        r["plan"] != plan()
        or r["parts"] != [sha(x) for x in parts]
        or r["mid"] != fingerprint(state)
        or r["gpu"] not in small.gen.GPUS
    ):
        raise ValueError("source")
    if (
        len(r["losses"]) != 4
        or r["losses"][:2] != losses
        or r["losses"] != r["replay"]
        or not r["stock"] == r["dense_loss"] == losses[0]
    ):
        raise ValueError("history")
    if (
        len(r["errors"]) != 72
        or len(r["changed"]) != 72
        or not all(0 < x <= 45 * 896 for x in r["changed"])
    ):
        raise ValueError("coverage")
    if any(not math.isfinite(x) or x < 0 for x in r["errors"] + r["losses"]):
        raise ValueError("numeric")
    for k, n in [("base", 3), ("final", 2)]:
        if len(r[k]) != n or len(set(r[k])) != 1 or len(bytes.fromhex(r[k][0])) != 32:
            raise ValueError("identity")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory), indent=2))
