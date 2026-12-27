"""One full pass on the independently replayed Python corpus. No evaluation arms."""

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import torch

from . import ms8_eval61 as fixed
from . import ms8_scalar62 as scalar
from . import ms8_train56 as recipe
from .ms8_edit_pilot import fingerprint, sha
from .ms8_prune58 import Pruner
from .ms8_salient import assistant_loss
from .ms8_train56 import BASE, BOUNDARIES, COUNT, LR, old, pairs, summarize

MANIFEST_SHA = recipe.MANIFEST_SHA
TRAIN_SHA = recipe.TRAIN_SHA
ROOT = recipe.ROOT

MASK = Path("runs/tp8-search60/16")
SIZE = 273802
MATRIX = 896 * 4864


def plan():
    return {
        **recipe.plan(),
        "arm": "scalar",
        "selection": fixed.boundary()["indices_le_i64"],
        "coordinates": SIZE,
        "initialization": "positive-zero",
    }


def layout(ids):
    if (
        ids.dtype != torch.long
        or ids.shape != (SIZE,)
        or not torch.all(ids[1:] > ids[:-1])
        or ids[0] < 0
        or ids[-1] >= 72 * MATRIX
    ):
        raise ValueError("invalid coordinates")
    counts = torch.bincount(ids // MATRIX, minlength=72).tolist()
    if not min(counts):
        raise ValueError("missing projection")
    return {
        (
            i,
            f"model.layers.{i // 3}.mlp.{('gate', 'up', 'down')[i % 3]}_proj.weight",
            (),
        ): (n,)
        for i, n in enumerate(counts)
    }


def editor_spec(ids):
    return scalar.spec(ids, old.small.REV, LR, 0.01)


def audit(model, ids, original, state):
    """Compare physical writes bitwise, undo in CPU scratch, hash every weight."""
    import hashlib

    digest = hashlib.sha256()
    keys = list(layout(ids))
    if list(state["records"]) != keys or state["spec"] != editor_spec(ids):
        raise ValueError("projection order")
    selected = {key[1]: key for key in keys}
    pos = 0
    changed = []
    for name, w in model.named_parameters():
        cpu = w.detach().to("cpu", copy=True).contiguous().view(-1)
        if name in selected:
            key = selected.pop(name)
            value = state["records"][key]["value"]
            end = pos + len(value)
            index = ids[pos:end] - key[0] * MATRIX
            if key[0] != len(changed) or not torch.equal(
                cpu[index].view(torch.int32), value.view(torch.int32)
            ):
                raise ValueError("physical writes")
            cpu.index_copy_(0, index, original[pos:end])
            pos = end
            changed.append(int(torch.count_nonzero(value)))
        digest.update(name.encode())
        digest.update(memoryview(cpu.numpy()))
    if pos != SIZE or selected or digest.hexdigest() != BASE:
        raise ValueError("frozen identity")
    return digest.hexdigest(), changed


def pack(state, spec, losses, ids):
    shapes = layout(ids)
    if (
        state["spec"] != editor_spec(ids)
        or state["version"] != 1
        or spec["selection"] != editor_spec(ids)[1]
    ):
        raise ValueError("editor identity")
    step = len(losses)
    if step not in BOUNDARIES or set(shapes) != set(state["records"]):
        raise ValueError("layout")
    for k, v in state["records"].items():
        if v["step"].item() != step or any(
            v[name].shape != shapes[k] for name in old.FIELDS
        ):
            raise ValueError("step")
    flat = torch.cat(
        [state["records"][k][name].reshape(-1) for k in shapes for name in old.FIELDS]
    )
    if (
        flat.numel() != 3 * SIZE
        or not flat.isfinite().all()
        or flat.dtype != torch.float32
    ):
        raise ValueError("invalid state")
    for i, x in enumerate(flat.tensor_split(4)):
        yield {
            "plan": spec,
            "step": step,
            "part": i,
            "losses": torch.tensor(losses, dtype=torch.float64),
            "values": x.clone(),
        }


def restore(parts, spec, step, ids):
    if spec["selection"] != editor_spec(ids)[1]:
        raise ValueError("selection")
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
            x.shape != (SIZE * 3 // 4 + int(i < (SIZE * 3) % 4),)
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
    for k, shape in layout(ids).items():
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
        "spec": editor_spec(ids),
        "records": records,
    }, history.tolist()


def run(directory, checkpoint, mask_folder=MASK):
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
    if (str(torch.__version__), torch.version.cuda, transformers.__version__) != (
        "2.14.1+cu130",
        "13.0",
        "4.57.6",
    ):
        raise ValueError("runtime drift")
    ids = fixed.mask(mask_folder)
    pruner = Pruner(model)
    if pruner.layout() != [[k[1], MATRIX] for k in layout(ids)]:
        raise ValueError("projection layout")
    stock = assistant_loss(model, tok, *examples[0])
    if stock != 0.30685240030288696:
        raise ValueError("056 stock loss drift")
    original = pruner.zero(ids)
    if pruner.audit(ids, original) != BASE:
        raise ValueError("initial identity")
    masked = assistant_loss(model, tok, *examples[0])
    history = []
    receipts = {}
    last = 0
    update_s = 0.0
    with scalar.ScalarEdit(model, ids, base_id=old.small.REV, lr=LR) as edit:
        initial = edit.state_dict()
        if (
            any(audit(model, ids, original, initial)[1])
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
            if base != BASE or min(changed) < 1:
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


def verify(folder, mask_folder=MASK):
    result = json.loads((folder / "result.json").read_bytes())
    spec = plan()
    pairs()
    ids = fixed.mask(mask_folder)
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
        state, losses = restore(parts, spec, step, ids)
        if (
            fingerprint(state) != r["state"]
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
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mask", type=Path, default=MASK)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.mask), indent=2, allow_nan=False))
