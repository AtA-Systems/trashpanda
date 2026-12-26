"""One full pass on the independently replayed Python corpus. No evaluation arms."""

import argparse
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

from . import ms8_train55 as old
from .ms8_edit_pilot import audit, fingerprint, sha
from .ms8_salient import assistant_loss

ROOT = Path("prepared/ms8-large/verified")
TRAIN_SHA = "c1f7159d60099df1aad9baffd1d7fcfc71a617fc5890fe73d711e9f6e6c416f6"
MANIFEST_SHA = "6892b8ffa4828a402d4b0cbab008e52f1c9920233a2eb4a904397769a57f94bc"
BASE = "b570713bae9847a0b394cbaa37f3722474ddf5563be7bac0d19cd0852facc9b1"
LR = 1e-5
COUNT = 26614
BOUNDARIES = (*range(1024, COUNT, 1024), COUNT)


def plan():
    return {
        "model": old.small.MODEL,
        "revision": old.small.REV,
        "arm": "refined",
        "manifest": MANIFEST_SHA,
        "train": TRAIN_SHA,
        "steps": COUNT,
        "selection": sha(json.dumps(old.indices("refined")).encode()),
        "seed": 42,
        "lr": LR,
        "clip": 1.0,
        "decay": 0.01,
        "coordinates": old.SIZE,
    }


def pairs(root=ROOT):
    data = (root / "train.jsonl").read_bytes()
    meta = (root / "manifest.json").read_bytes()
    if sha(data) != TRAIN_SHA or sha(meta) != MANIFEST_SHA:
        raise ValueError("dataset pin")
    m = json.loads(meta)
    if (
        m["verification"] != "verified"
        or m["train"]["sha256"] != TRAIN_SHA
        or m["train"]["rows"] != COUNT
    ):
        raise ValueError("manifest")
    items = []
    seen = set()
    for line in data.splitlines():
        row = json.loads(line)
        if row["id"] in seen or not row["user"] or not row["assistant"]:
            raise ValueError("record")
        seen.add(row["id"])
        items.append((row["user"], row["assistant"]))
    if len(items) != COUNT:
        raise ValueError("rows")
    return items


def pack(state, spec, losses):
    layout = old.shapes("refined")
    step = len(losses)
    if step not in BOUNDARIES or set(layout) != set(state["records"]):
        raise ValueError("layout")
    for k, v in state["records"].items():
        if v["step"].item() != step or any(
            v[name].shape != layout[k] for name in old.FIELDS
        ):
            raise ValueError("step")
    flat = torch.cat(
        [state["records"][k][name].reshape(-1) for k in layout for name in old.FIELDS]
    )
    if (
        flat.numel() != 3 * old.SIZE
        or not flat.isfinite().all()
        or flat.dtype != torch.float32
    ):
        raise ValueError("invalid state")
    for i, x in enumerate(flat.chunk(4)):
        yield {
            "plan": spec,
            "step": step,
            "part": i,
            "losses": torch.tensor(losses, dtype=torch.float64),
            "values": x.clone(),
        }


def restore(parts, spec, step):
    if len(parts) != 4 or step not in BOUNDARIES:
        raise ValueError("incomplete boundary")
    chunks = []
    history = None
    for i, part in enumerate(parts):
        if not 0 < len(part) < 10 * 2**20:
            raise ValueError("size")
        rec = torch.load(io.BytesIO(part), map_location="cpu", weights_only=True)
        x = rec.pop("values")
        losses = rec.pop("losses")
        if rec != {"plan": spec, "step": step, "part": i}:
            raise ValueError("metadata")
        if (
            x.shape != (old.SIZE * 3 // 4,)
            or x.dtype != torch.float32
            or not x.isfinite().all()
        ):
            raise ValueError("shard")
        if (
            losses.shape != (step,)
            or losses.dtype != torch.float64
            or not losses.isfinite().all()
            or (losses < 0).any()
        ):
            raise ValueError("losses")
        if history is not None and not torch.equal(losses, history):
            raise ValueError("history")
        history = losses
        chunks.append(x)
    flat = torch.cat(chunks)
    pos = 0
    records = {}
    for k, shape in old.shapes("refined").items():
        v = {"step": torch.tensor(float(step))}
        n = math.prod(shape)
        for name in old.FIELDS:
            v[name] = flat[pos : pos + n].view(shape).clone()
            pos += n
        if (v["exp_avg_sq"] < 0).any():
            raise ValueError("variance")
        records[k] = v
    if pos != flat.numel():
        raise ValueError("shape")
    return {
        "version": 1,
        "spec": (old.small.REV, old.pilot.SHAPE, LR, 0.01),
        "records": records,
    }, history.tolist()


def editor(model):
    return old.pilot.DenseEdit(
        model, old.indices("refined"), base_id=old.small.REV, lr=LR
    )


def summarize(losses, previous):
    return {
        "mean": statistics.mean(losses[previous:]),
        "cumulative": statistics.mean(losses),
        "history_sha": sha(json.dumps(losses).encode()),
    }


def run(directory, checkpoint):
    import transformers

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() not in old.small.gen.GPUS
    ):
        raise RuntimeError("one T4")
    start = time.monotonic()
    examples = pairs()
    spec = plan()
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = old.small.load("fp32")
    model.eval()
    model.requires_grad_(False)
    stock = assistant_loss(model, tok, *examples[0])
    history = []
    receipts = {}
    last = 0
    update_s = 0.0
    with editor(model) as edit:
        initial = edit.state_dict()
        if (
            audit(model, initial, initial)[0] != BASE
            or assistant_loss(model, tok, *examples[0]) != stock
        ):
            raise ValueError("base identity")
        for step, pair in enumerate(examples, 1):
            before = time.monotonic()
            loss = assistant_loss(model, tok, *pair, backward=True)
            if step == 1 and stock != loss:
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
            base, changed = audit(model, initial, state)
            if base != BASE or min(changed) < 1:
                raise ValueError("frozen coordinates")
            folder = directory / str(step)
            folder.mkdir()
            parts = []
            for i, shard in enumerate(pack(state, spec, history)):
                path = folder / f"part{i}.pt"
                with path.open("xb") as f:
                    torch.save(shard, f)
                data = checkpoint(path)
                if data != path.read_bytes():
                    raise ValueError("round trip")
                parts.append(data)
            recovered, hist = restore(parts, spec, step)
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
        "records": receipts,
        "peak": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
    }


def verify(folder):
    result = json.loads((folder / "result.json").read_bytes())
    spec = plan()
    pairs()
    if (
        result["plan"] != spec
        or result["gpu"] not in old.small.gen.GPUS
        or set(result["records"]) != set(map(str, BOUNDARIES))
    ):
        raise ValueError("plan")
    history = []
    for step in BOUNDARIES:
        r = result["records"][str(step)]
        parts = [(folder / str(step) / f"part{i}.pt").read_bytes() for i in range(4)]
        state, losses = restore(parts, spec, step)
        if (
            fingerprint(state) != r["state"]
            or r["parts"] != [sha(p) for p in parts]
            or history != losses[: len(history)]
            or losses[0] != result["stock_first"]
        ):
            raise ValueError("boundary")
        if (
            r["base"] != BASE
            or len(r["changed"]) != len(state["records"])
            or not all(
                0 < x <= math.prod(shape)
                for x, shape in zip(
                    r["changed"], old.shapes("refined").values(), strict=True
                )
            )
        ):
            raise ValueError("identity")
        if any(r[k] != v for k, v in summarize(losses, len(history)).items()):
            raise ValueError("summary")
        history = losses
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2, allow_nan=False))
