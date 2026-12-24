"""Three independent NQ action scorers. Training only, not end-to-end retrieval."""

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from trashpanda import checkpoint as cp
from trashpanda.cognition.wiki_core import WikiCore

RUNS = {"pre11": 11, "scratch11": 11, "scratch23": 23}
HALF = 1250
MAX = 20000


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lr_factor(step):
    if step <= 1000:
        return step / 1000
    return (1 + math.cos(math.pi * (step - 1000) / (MAX - 1000))) / 2


def optimizer(model, pretrained, cuda):
    base = list(model.backbone_parameters())
    ids = {id(p) for p in base}
    top = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW(
        [
            {"params": base, "peak": 2e-5 if pretrained else 3e-4},
            {"params": top, "peak": 3e-4},
        ],
        weight_decay=0.01,
        fused=cuda,
    )


class Data:
    def __init__(self, path, device):
        with np.load(path) as a:
            q, d, r, x, y = (
                torch.from_numpy(a[k]) for k in ("q", "docs", "refs", "x", "y")
            )
        self.count = len(q)
        sizes = d.ne(0).sum(1)[r.long()]
        sizes[:, :2, 1:] = 0
        qlen = q.ne(0).sum(1)
        self.lengths = (sizes.max(2).values + qlen[:, None]).numpy()
        self.tokens = (
            sizes.sum(2) + qlen[:, None] * torch.tensor([1, 1, 5, 5])
        ).numpy()
        self.q, self.d, self.r, self.x, self.y, self.qlen = (
            t.to(device) for t in (q, d, r, x, y, qlen)
        )
        self.pos = torch.arange(256, device=device)[None, None, :]

    def batch(self, i, v, k, length):
        q = self.q[i]
        n = self.qlen[i, None, None]
        ref = self.r[i, v, :k]
        doc = self.d[ref.long()]
        pos = self.pos[:, :, :length]
        post = pos >= n
        query = F.pad(q, (0, length - q.size(1)))[:, None, :]
        idx = (pos - n).clamp(0, self.d.size(1) - 1).expand(-1, k, -1)
        ids = torch.where(post, doc.gather(2, idx), query)
        ids = ids.masked_fill((pos - n) >= self.d.size(1), 0)
        return (ids, post.expand_as(ids).int(), self.x[i, v, :k]), self.y[i, v]


def schedule(data, seed, epoch):
    """Each view exactly once, with one local and one remote microbatch per update."""
    rng = np.random.default_rng(seed * 100 + epoch)
    parts = []
    for group in [0, 2]:
        codes = rng.permutation(2 * data.count)
        i = codes // 2
        v = codes % 2 + group
        order = np.argsort(data.lengths[i, v], kind="stable").reshape(-1, 32)
        rng.shuffle(order, axis=0)
        i = i[order]
        v = v[order]
        width = (data.lengths[i, v].max(1) + 31) // 32 * 32
        parts.append((i, v, width, data.tokens[i, v].sum(1)))
    return parts


def load_inputs(root, device):
    config = root / "prepare.json"
    meta = json.loads(config.read_bytes())
    pins = root / "ranker.json"
    if sha(pins) != meta["ranker_sha256"]:
        raise ValueError("ranker manifest")
    ranker = json.loads(pins.read_bytes())
    if sha(root / "model.safetensors") != ranker["sha256"]["model.safetensors"]:
        raise ValueError("weights")
    for part in ["train", "dev"]:
        if sha(root / f"{part}.npz") != meta[f"{part}-stats"]["sha256"]:
            raise ValueError("view digest")
    data = Data(root / "train.npz", device)
    dev = Data(root / "dev.npz", device)
    if data.count != 40000 or dev.count != 2000:
        raise ValueError("unexpected data size")
    return data, dev, meta, ranker, sha(config)


def accepted(meta):
    reject = meta["dev_review"]["excluded_zero_based"]
    keep = [i for i in range(200) if i not in reject]
    if len(keep) != 128:
        raise ValueError("development mask")
    return keep


@torch.inference_mode()
def evaluate(model, dev, indices):
    model.eval()
    pred = []
    targets = []
    for v in range(4):
        outputs = []
        labels = []
        for j in range(0, len(indices), 32):
            rows = indices[j : j + 32]
            i = torch.tensor(rows, device=dev.q.device)
            args, y = dev.batch(i, v, 1 if v < 2 else 5, 256)
            logits = model(*args)
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("development logits")
            outputs.extend(logits.argmax(-1).tolist())
            labels.extend(y.tolist())
        pred.append(bytes(outputs).hex())
        targets.append(bytes(labels).hex())
    counts = [
        sum(i == j for i, j in zip(bytes.fromhex(a), bytes.fromhex(b), strict=True))
        for a, b in zip(pred, targets, strict=True)
    ]
    return {
        "n": len(indices),
        "correct": counts,
        "predictions": pred,
        "targets": targets,
    }


class Fit:
    def __init__(self, name, weights, root, identity, ranker):
        self.name = name
        self.seed = RUNS[name]
        self.stream = torch.cuda.Stream()
        self.root = root
        self.identity, self.ranker = identity, ranker
        torch.manual_seed(self.seed)
        with torch.cuda.stream(self.stream):
            model = WikiCore()
            if name == "pre11":
                model.load_ranker(weights)
            if sum(p.numel() for p in model.parameters()) != 4991873:
                raise ValueError("parameter count")
            self.model = model.cuda()
            self.opt = optimizer(self.model, name == "pre11", True)
            self.scaler = torch.amp.GradScaler(
                "cuda", init_scale=32, growth_interval=1000000
            )
            self.loss = torch.zeros((), device="cuda")
        self.best = -1
        self.best_step = 0
        self.latest = 0
        self.tokens = 0
        self.count = 0
        self.saved = None
        self.stopped = False

    def backward(self, step, group, data, plan, weight):
        with torch.cuda.stream(self.stream):
            if group == 0:
                self.model.train()
                self.opt.zero_grad(set_to_none=True)
                for g in self.opt.param_groups:
                    g["lr"] = g["peak"] * lr_factor(step)
            torch.cuda.manual_seed(self.seed * 100000 + 2 * step + group)
            i, v, length, tokens = plan[group]
            j = (step - 1) % len(i)
            idx = i[j]
            view = v[j]
            self.tokens += int(tokens[j])
            args, y = data.batch(idx, view, 1 if group == 0 else 5, int(length[j]))
            with torch.autocast("cuda", dtype=torch.float16):
                objective = F.cross_entropy(self.model(*args), y, reduction="none")
                loss = (objective * weight[idx, view]).sum() / 64
            self.loss += loss.detach()
            self.scaler.scale(loss).backward()

    def update(self):
        with torch.cuda.stream(self.stream):
            self.scaler.step(self.opt)
            self.scaler.update()
            self.count += 1

    def check(self, step):
        if (
            not math.isfinite(self.loss.item())
            or self.scaler.get_scale() != 32
            or self.opt.state[self.model.project.weight]["step"].item() != step
        ):
            raise FloatingPointError("non-finite loss or skipped update")

    def save(self, step):
        path = self.root / f"{self.name}-{step}.pt"
        cp.save_checkpoint(
            path,
            model=self.model,
            optimizer=self.opt,
            state=cp.TrainingState(step, self.tokens, 2 * step),
            config={
                "name": self.name,
                "seed": self.seed,
                "max": MAX,
                "batch": 64,
                "script": sha(Path(__file__)),
            },
            sampler_state={"next_step": step + 1, "seed": self.seed},
            tokenizer_snapshot=self.ranker,
            data_identity=self.identity,
            extra={
                "scaler": self.scaler.state_dict(),
                "best": self.best,
                "best_step": self.best_step,
            },
        )
        return path


def train(root, out, deadline, emit, store):
    from safetensors.torch import load_file

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise ValueError("one T4 required")
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    data, dev, meta, ranker, identity = load_inputs(root, "cuda")
    keep = accepted(meta)
    weights = load_file(root / "model.safetensors")
    lanes = [Fit(name, weights, out, identity, ranker) for name in RUNS]
    weights_per_view = torch.tensor([1.0, 0.5, 1.0, 0.5], device="cuda").repeat(
        data.count, 1
    )
    audit = meta["train_review"]
    weights_per_view[audit["ambiguous"] + audit["clear"], 1:] = 0
    torch.cuda.synchronize()
    emit(
        {
            "tag": "setup",
            "hardware": torch.cuda.get_device_name(),
            "memory": torch.cuda.get_device_properties(0).total_memory,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "data": identity,
            "runner": sha(Path(__file__)),
            "wiki_core": sha(
                Path(__file__).resolve().parents[1]
                / "src/trashpanda/cognition/wiki_core.py"
            ),
        }
    )
    active = list(lanes)
    plans = {}
    last = time.monotonic()
    reason = "complete"
    for step in range(1, MAX + 1):
        if step % 2500 == 1:
            epoch = (step - 1) // 2500
            for seed in (11, 23):
                plans[seed] = [
                    (
                        torch.as_tensor(i, device="cuda"),
                        torch.as_tensor(v, device="cuda"),
                        w,
                        t,
                    )
                    for i, v, w, t in schedule(data, seed, epoch)
                ]
            torch.cuda.synchronize()
        for group in (0, 1):
            for lane in active:
                lane.backward(step, group, data, plans[lane.seed], weights_per_view)
        for lane in active:
            lane.update()
        torch.cuda.synchronize()
        if step == 16:
            # Strict saved-state round trip before continuing the same trajectories.
            lane = lanes[0]
            lane.check(step)
            probe_start = time.monotonic()
            evaluate(lane.model, dev, keep)
            path = lane.save(step)
            store(path, "probe")
            before = lane.model.project.weight.detach().clone()
            payload = cp.load_checkpoint(path, model=lane.model, optimizer=lane.opt)
            lane.scaler.load_state_dict(payload["extra"]["scaler"])
            if (
                payload["data_identity"] != identity
                or payload["state"]["update_step"] != step
                or not torch.equal(before, lane.model.project.weight)
            ):
                raise ValueError("probe restore")
            lane.check(step)
            del payload
            torch.cuda.synchronize()
            probe_cost = time.monotonic() - probe_start
            emit(
                {
                    "tag": "restored",
                    "step": step,
                    "validation_and_save_seconds": probe_cost,
                }
            )
            last = time.monotonic()
        if step % 250 == 0 or step == 64:
            for lane in active:
                lane.check(step)
            mem = torch.cuda.max_memory_reserved()
            remaining = deadline - time.time()
            emit(
                {
                    "tag": "progress",
                    "step": step,
                    "active": [x.name for x in active],
                    "seconds": time.monotonic() - last,
                    "remaining": remaining,
                    "reserved": mem,
                }
            )
            if step == 64 and (
                mem > torch.cuda.get_device_properties(0).total_memory - 2 * 1024**3
                or (time.monotonic() - last) / 48 * HALF + 3 * probe_cost + 300
                > remaining
            ):
                raise RuntimeError("insufficient headroom for one validation interval")
            last = time.monotonic()
        if time.time() >= deadline:
            reason = "budget"
            break
        if step % HALF:
            continue
        for lane in active:
            if time.time() >= deadline:
                reason = "budget"
                break
            val = evaluate(lane.model, dev, keep)
            score = sum(val["correct"])
            if score > lane.best:
                lane.best = score
                lane.best_step = step
            lane.stopped = step >= 5000 and step - lane.best_step >= 4 * HALF
            path = lane.save(step)
            store(path, "validation")
            lane.latest = step
            emit(
                dict(
                    tag="validation",
                    name=lane.name,
                    step=step,
                    loss=lane.loss.item() / lane.count,
                    best_step=lane.best_step,
                    stopped=lane.stopped,
                    sha256=sha(path),
                    **val,
                )
            )
            lane.loss.zero_()
            lane.count = 0
        active = [lane for lane in active if not lane.stopped]
        torch.cuda.synchronize()
        last = time.monotonic()
        if not active or reason == "budget":
            break
    for lane in lanes:
        if lane.best_step and time.time() < deadline + 180:
            path = out / f"{lane.name}-{lane.best_step}.pt"
            cp.load_checkpoint(path, model=lane.model)
            val = evaluate(lane.model, dev, list(range(200, 2000)))
            emit(dict(tag="weak", name=lane.name, step=lane.best_step, **val))
    emit(
        {
            "tag": "end",
            "reason": reason,
            "peak": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "latest": {x.name: x.latest for x in lanes},
            "best": {x.name: x.best_step for x in lanes},
        }
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=int, required=True)
    args = p.parse_args()
    if not 0 < args.seconds <= 6600:
        raise ValueError("invalid worker budget")
    args.out.mkdir(exist_ok=False)
    with (args.out / "events.jsonl").open("x") as f:

        def emit(record):
            print(json.dumps(record), file=f, flush=True)

        train(
            args.inputs,
            args.out,
            time.time() + args.seconds,
            emit,
            lambda path, kind: None,
        )


if __name__ == "__main__":
    main()
