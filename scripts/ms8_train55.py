"""Matched one-pass FP32 specialization with portable, exact checkpoints."""

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from . import ms8_edit_pilot as pilot
from . import (
    ms8_lessons_extra,
    ms8_lessons_graph,
    ms8_lessons_math,
    ms8_lessons_state,
    ms8_lessons_text,
    ms8_wide,
)
from . import ms8_salient as s
from . import ms8_small as small

ARMS = ("refined", "matched", "target", "random", "lora")
GLOBAL = "ec7e7c2eb4064d2317aa5d137a017bec7d35886d5acd727a95eaa4282b7aa097"
SIZE = 2903040
STEPS = (64, 256)
FIELDS = ("value", "exp_avg", "exp_avg_sq")


def lessons():
    # Exclude conceptual neighbors identified before training, even when wording differs.
    excluded = {
        "tx_setting",
        "tx_suffix_chain",
        "tx_route_parts",
        "tx_pipe_fields",
        "tx_canonical_tags",
        "tx_session_sizes",
        "st_sessions",
        "st_waves",
        "gr_rounds",
        "st_meter",
        "st_windows",
        "st_leaders",
    }
    return tuple(
        row
        for mod in (
            ms8_lessons_graph,
            ms8_lessons_math,
            ms8_lessons_state,
            ms8_lessons_text,
            ms8_lessons_extra,
        )
        for row in mod.cases()
        if row[0] not in excluded
    )


def pairs():
    items = []
    for i, (entry, spec, starter, solution, checks) in enumerate(lessons()):
        example = checks.strip().splitlines()[0].replace("candidate(", entry + "(")
        lead = (
            "Repair this function."
            if i % 2 == 0
            else "Do not change the function signature. Correct the bug."
        )
        q = f"{lead} Return only the complete function in one Python code block.\n{spec}\n```python\n{starter.strip()}\n```\nExample:\n{example}"
        items.append((q, "```python\n" + solution.strip() + "\n```"))
    for j, c in enumerate(ms8_wide.cases()):
        items.append(
            (
                s.ms8_repair.request(c, ("plain", "negative")[j % 2]),
                s.ms8_traincases.answer(c),
            )
        )
    if (
        len(items) != 256
        or len({q for q, _ in items}) != 256
        or len({a for _, a in items}) != 256
    ):
        raise ValueError("training inventory")
    random.Random(42).shuffle(items)
    return items


def indices(arm):
    if arm not in ARMS:
        raise ValueError("arm")
    if arm == "lora":
        return {}
    global_mask = arm in ARMS[:2]
    source = "054" if global_mask else "052"
    data = Path(f"reports/cognition/COG-EXP-{source}-paired.json").read_bytes()
    if pilot.sha(data) != (GLOBAL if global_mask else pilot.PIN):
        raise ValueError("pin")
    mask = json.loads(data)["selection"][
        "target" if arm in ("refined", "target") else "random"
    ]
    if len(mask) != 24 or sum(map(len, mask)) != 1080:
        raise ValueError("coverage")
    return {i: rows for i, rows in enumerate(mask) if rows}


def plan(arm):
    return {
        "arm": arm,
        "model": small.MODEL,
        "revision": small.REV,
        "order": pilot.sha(json.dumps(pairs()).encode()),
        "selection": pilot.sha(json.dumps(indices(arm)).encode()),
        "checkpoints": list(STEPS),
        "seed": 42,
        "lr": pilot.LR,
        "clip": 1.0,
        "weight_decay": 0.01,
        "coordinates": SIZE,
    }


def shapes(arm):
    if arm != "lora":
        return {
            (i, n, tuple(rows)): (len(rows), 896)
            for i, rows in indices(arm).items()
            for n in pilot.NAMES
        }
    out = {}
    for i in range(24):
        for name in pilot.NAMES:
            x, y = (4864, 896) if name == "down_proj" else (896, 4864)
            out[i, name, "A"] = (7, x)
            out[i, name, "B"] = (y, 7)
    return out


def pack(state, spec, losses):
    layout = shapes(spec["arm"])
    step = len(losses)
    if step not in STEPS or set(layout) != set(state["records"]):
        raise ValueError("layout")
    for key, v in state["records"].items():
        if v["step"].item() != step or any(v[k].shape != layout[key] for k in FIELDS):
            raise ValueError("step")
    x = torch.cat(
        [state["records"][key][k].reshape(-1) for key in layout for k in FIELDS]
    )
    if x.numel() != SIZE * 3 or x.dtype != torch.float32 or not x.isfinite().all():
        raise ValueError("coordinates")
    for i, chunk in enumerate(x.chunk(4)):
        yield {
            "plan": spec,
            "step": step,
            "part": i,
            "history": list(losses),
            "tensor": chunk.clone(),
        }


def unpack(parts, spec, step):
    if step not in STEPS or len(parts) != 4:
        raise ValueError("incomplete")
    pieces = []
    for i, data in enumerate(parts):
        if not 0 < len(data) < 10 * 2**20:
            raise ValueError("size")
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if i == 0:
            history = obj["history"]
        x = obj.pop("tensor")
        if (
            obj != {"plan": spec, "step": step, "part": i, "history": history}
            or len(history) != step
            or not all(math.isfinite(v) and v >= 0 for v in history)
        ):
            raise ValueError("metadata")
        if (
            x.shape != (SIZE * 3 // 4,)
            or x.dtype != torch.float32
            or not x.isfinite().all()
        ):
            raise ValueError("shard")
        pieces.append(x)
    flat = torch.cat(pieces)
    pos = 0
    records = {}
    for key, shape in shapes(spec["arm"]).items():
        record = {"step": torch.tensor(float(step))}
        for k in FIELDS:
            n = math.prod(shape)
            record[k] = flat[pos : pos + n].reshape(shape).clone()
            pos += n
        if (record["exp_avg_sq"] < 0).any():
            raise ValueError("negative variance")
        records[key] = record
    if pos != len(flat):
        raise ValueError("unused bytes")
    return {
        "version": 1,
        "spec": (small.REV, pilot.SHAPE, pilot.LR, 0.01),
        "records": records,
    }, history


def editor(model, arm):
    if arm == "lora":
        from .ms8_lora55 import LoRA

        return LoRA(model, base_id=small.REV, lr=pilot.LR)
    return pilot.DenseEdit(model, indices(arm), base_id=small.REV, lr=pilot.LR)


def counts(tok):
    lengths = []
    for q, a in pairs():
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True
        )
        ids = tok(a, add_special_tokens=False)["input_ids"]
        lengths.append([len(prefix) + len(ids), len(ids) + 1])
    return lengths


def run(directory, checkpoint, arm):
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
    spec = plan(arm)
    model, tok = small.load("fp32")
    model.eval()
    model.requires_grad_(False)
    examples = pairs()
    lengths = counts(tok)
    probes = s.panels()[1]

    def measure():
        return {
            k: [s.assistant_loss(model, tok, *p) for p in v] for k, v in probes.items()
        }

    stock = measure()
    losses = []
    records = {}
    train_seconds = 0.0

    def audit(initial, state):
        if arm != "lora":
            return pilot.audit(model, initial, state)
        h, _ = pilot.audit(model, {"records": {}}, {"records": {}})
        return h, [
            int((v["value"] != initial["records"][k]["value"]).sum())
            for k, v in state["records"].items()
        ]

    with editor(model, arm) as edit:
        initial = edit.state_dict()
        base, _ = audit(initial, initial)
        if measure() != stock or sum(p.numel() for p in edit.masters) != SIZE:
            raise ValueError("zero edit")
        for step, pair in enumerate(examples, 1):
            t = time.monotonic()
            losses.append(s.assistant_loss(model, tok, *pair, backward=True))
            edit.step(max_grad_norm=1.0)
            torch.cuda.synchronize()
            train_seconds += time.monotonic() - t
            if step % 16 == 0:
                print(f"{arm}: {step} updates", file=sys.stderr, flush=True)
            if step not in STEPS:
                continue
            state = edit.state_dict()
            identity, changed = audit(initial, state)
            if identity != base or min(changed) < 1:
                raise ValueError("identity or inactive slice")
            values = measure()
            parts = []
            folder = directory / str(step)
            folder.mkdir()
            for i, obj in enumerate(pack(state, spec, losses)):
                path = folder / f"part{i}.pt"
                with path.open("xb") as f:
                    torch.save(obj, f)
                data = checkpoint(path)
                if data != path.read_bytes():
                    raise ValueError("restore bytes")
                parts.append(data)
            restored, history = unpack(parts, spec, step)
            digest = pilot.fingerprint(state)
            if losses != history or pilot.fingerprint(restored) != digest:
                raise ValueError("roundtrip")
            edit.load_state_dict(restored)
            if pilot.fingerprint(edit.state_dict()) != digest or measure() != values:
                raise ValueError("reload")
            records[str(step)] = {
                "state": digest,
                "parts": [pilot.sha(x) for x in parts],
                "base": identity,
                "changed": changed,
                "values": values,
                "train_s": train_seconds,
            }
    return {
        "plan": spec,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "base": base,
        "lengths": lengths,
        "stock": stock,
        "records": records,
        "losses": losses,
        "seconds": time.monotonic() - start,
        "peak": torch.cuda.max_memory_allocated(),
    }


def verify(directory, arm):
    r = json.loads((directory / "result.json").read_bytes())
    spec = plan(arm)
    if (
        r["plan"] != spec
        or r["gpu"] not in small.gen.GPUS
        or len(r["lengths"]) != 256
        or len(r["losses"]) != 256
        or not all(1 < b <= a <= 1024 for a, b in r["lengths"])
    ):
        raise ValueError("source")
    s.validate(r["stock"])
    stock = json.loads(Path("reports/cognition/COG-EXP-052-paired.json").read_bytes())[
        "values"
    ]["stock"]
    if stock != r["stock"]:
        raise ValueError("stock mismatch")
    for step in STEPS:
        rec = r["records"][str(step)]
        parts = [(directory / str(step) / f"part{i}.pt").read_bytes() for i in range(4)]
        state, history = unpack(parts, spec, step)
        if (
            rec["parts"] != [pilot.sha(x) for x in parts]
            or rec["state"] != pilot.fingerprint(state)
            or history != r["losses"][:step]
        ):
            raise ValueError("checkpoint")
        if (
            rec["base"] != r["base"]
            or len(rec["changed"]) != len(shapes(arm))
            or min(rec["changed"]) < 1
            or sum(rec["changed"]) > SIZE
        ):
            raise ValueError("identity")
        s.validate(rec["values"])
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.arm), indent=2, allow_nan=False))
