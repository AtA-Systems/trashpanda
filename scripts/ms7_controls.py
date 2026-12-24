"""Offline CPU controls: python -m scripts.ms7_controls DATA_DIR OUT_DIR."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from scripts import train_ms7 as train
from trashpanda import checkpoint as cp
from trashpanda.cognition import wiki_policy

REPORTS = Path(__file__).resolve().parents[1] / "reports/cognition"
PREPARE = REPORTS / "COG-EXP-021-prepare.json"
RANKER = REPORTS / "COG-EXP-021-ranker.json"
SEED = 11
PEAK = 0.0003


class Scalar(nn.Module):
    """Shared pointwise scorer with a learned SEARCH and DECLINE logit."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1))
        self.action = nn.Parameter(torch.zeros(2))

    def logits(self, x):
        b, k, _ = x.shape
        slots = self.score(x).squeeze(-1)
        slots = slots.masked_fill(~x.any(-1), -torch.inf)
        return torch.cat((slots, self.action[int(k == 5)].expand(b, 1)), 1)

    def forward(self, ids, types, features):
        return self.logits(features)


class Native(nn.Module):
    """Raw pinned sequence-classifier logits. A tie accepts the first slot."""

    def __init__(self, classifier, thresholds):
        super().__init__()
        self.classifier = classifier
        self.thresholds = thresholds

    def scores(self, ids, types):
        b, k, _ = ids.shape
        flat = ids.flatten(0, 1)
        active = flat.ne(0).any(1)
        tokens = flat[active]
        logits = self.classifier(
            input_ids=tokens,
            attention_mask=tokens.ne(0),
            token_type_ids=types.flatten(0, 1)[active],
        ).logits
        return (
            logits.new_full((b * k,), -torch.inf)
            .masked_scatter(active, logits)
            .view(b, k)
        )

    def forward(self, ids, types, features):
        scores = self.scores(ids, types)
        key = "local" if ids.size(1) == 1 else "returned"
        action = scores.new_full((len(ids), 1), self.thresholds[key])
        return torch.cat((scores, action), 1)


def native_model(directory, thresholds):
    from safetensors.torch import load_file
    from transformers import BertConfig, BertForSequenceClassification

    config = BertConfig.from_json_file(str(directory / "config.json"))
    classifier = BertForSequenceClassification(config)
    weights = load_file(directory / "model.safetensors", device="cpu")
    # Older HF snapshots persisted this deterministic, now nonpersistent buffer.
    positions = weights.pop("bert.embeddings.position_ids", None)
    if positions is not None and not torch.equal(
        positions, classifier.bert.embeddings.position_ids
    ):
        raise ValueError("unexpected native position IDs")
    classifier.load_state_dict(weights, strict=True)
    return Native(classifier, thresholds).eval()


def select_threshold(scores, targets):
    """[2,N,K] paired supported/negative views. Enumerate distinct decisions."""
    if not torch.isfinite(scores).all():
        raise FloatingPointError("invalid native development scores")
    maxima, slots = scores.max(-1)
    levels = maxima.unique(sorted=True)
    above = torch.nextafter(levels[-1:], torch.full_like(levels[-1:], torch.inf))
    levels = torch.cat((levels, above))
    choices = torch.where(maxima >= levels[:, None, None], slots, scores.size(-1))
    correct = (choices == targets).sum(-1)
    best = int(correct.sum(-1).argmax())
    return levels[best].item(), correct[best].tolist()


@torch.inference_mode()
def calibrate(model, dev, keep):
    thresholds = {}
    correct = []
    for group, name, k in [(0, "local", 1), (2, "returned", 5)]:
        views = []
        for v in (group, group + 1):
            chunks = []
            for start in range(0, len(keep), 32):
                i = torch.tensor(keep[start : start + 32])
                (ids, types, _), _ = dev.batch(i, v, k, 256)
                chunks.append(model.scores(ids, types))
            views.append(torch.cat(chunks))
        targets = dev.y[keep, group : group + 2].T
        thresholds[name], counts = select_threshold(torch.stack(views), targets)
        correct.extend(counts)
    return {"thresholds": thresholds, "correct": correct, "n": len(keep)}


def view_weights(count, review):
    weights = torch.tensor([1.0, 0.5, 1.0, 0.5]).repeat(count, 1)
    weights[review["ambiguous"] + review["clear"], 1:] = 0
    return weights


def fit_scalar(data, dev, keep, review, identity, ranker, out):
    torch.manual_seed(SEED)
    model = Scalar()
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK, weight_decay=0.01)
    weights = view_weights(data.count, review)
    config = {
        "name": "scalar",
        "seed": SEED,
        "peak": PEAK,
        "max": train.MAX,
        "batch": 64,
        "script": train.sha(Path(__file__)),
    }
    history = []
    best, best_step, tokens = -1, 0, 0
    loss_sum = 0.0
    per_epoch = data.count * 2 // 32
    for step in range(1, train.MAX + 1):
        epoch, j = divmod(step - 1, per_epoch)
        if j == 0:
            plan = train.schedule(data, SEED, epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = PEAK * train.lr_factor(step)
        for k, (indices, views, _, counts) in zip((1, 5), plan, strict=True):
            i, v = torch.from_numpy(indices[j]), torch.from_numpy(views[j])
            tokens += int(counts[j])
            logits = model.logits(data.x[i, v, :k])
            losses = F.cross_entropy(logits, data.y[i, v], reduction="none")
            loss = (losses * weights[i, v]).sum() / 64
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite scalar loss")
            loss.backward()
            loss_sum += loss.item()
        optimizer.step()
        if step % train.HALF:
            continue
        val = train.evaluate(model, dev, keep)
        score = sum(val["correct"])
        improved = score > best
        if improved:
            best, best_step = score, step
        history.append(dict(step=step, loss=loss_sum / train.HALF, **val))
        loss_sum = 0.0
        for kind in ["best", "latest"] if improved else ["latest"]:
            cp.save_checkpoint(
                out / f"scalar-{kind}.pt",
                model=model,
                optimizer=optimizer,
                state=cp.TrainingState(step, tokens, 2 * step),
                config=config,
                sampler_state={"next_step": step + 1, "seed": SEED},
                tokenizer_snapshot=ranker,
                data_identity=identity,
                extra={"best": best, "best_step": best_step},
            )
        if step >= 5000 and step - best_step >= 4 * train.HALF:
            break
    return {
        "config": config,
        "best_step": best_step,
        "latest_step": step,
        "best_correct": best,
        "validation": history,
        "sha256": {k: train.sha(out / f"scalar-{k}.pt") for k in ("best", "latest")},
    }


def check_ranker(directory, ranker):
    for name, digest in ranker["sha256"].items():
        if train.sha(directory / name) != digest:
            raise ValueError(f"ranker mismatch: {name}")


def load_control(name: str, ranker_dir: Path, out_dir: Path) -> wiki_policy.CorePolicy:
    torch.set_num_threads(1)
    if name not in ("scalar", "native"):
        raise ValueError("expected scalar or native")
    report = json.loads((out_dir / "controls.json").read_bytes())
    check_ranker(ranker_dir, report["ranker"])
    if name == "scalar":
        path = out_dir / "scalar-best.pt"
        if train.sha(path) != report["scalar"]["sha256"]["best"]:
            raise ValueError("scalar checkpoint digest")
        model = Scalar()
        payload = cp.load_checkpoint(path, model=model)
        if payload["data_identity"] != report["data_identity"]:
            raise ValueError("scalar data identity")
    else:
        model = native_model(ranker_dir, report["native"]["thresholds"])
    return wiki_policy.CorePolicy(
        model, Tokenizer.from_file(str(ranker_dir / "tokenizer.json"))
    )


def run(root, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    meta = json.loads(PREPARE.read_bytes())
    identity = train.sha(PREPARE)
    if train.sha(RANKER) != meta["ranker_sha256"]:
        raise ValueError("ranker manifest")
    ranker = json.loads(RANKER.read_bytes())
    check_ranker(root / "ranker", ranker)
    hashes = {p: train.sha(root / f"{p}.npz") for p in ("train", "dev")}
    if any(d != meta[f"{p}-stats"]["sha256"] for p, d in hashes.items()):
        raise ValueError("prepared view digest")
    data = train.Data(root / "train.npz", "cpu")
    dev = train.Data(root / "dev.npz", "cpu")
    if (data.count, dev.count) != (40000, 2000):
        raise ValueError("unexpected split sizes")
    keep = train.accepted(meta)
    out.mkdir(parents=True, exist_ok=False)
    before = time.monotonic()
    scalar = fit_scalar(data, dev, keep, meta["train_review"], identity, ranker, out)
    scalar["seconds"] = time.monotonic() - before
    before = time.monotonic()
    native = calibrate(native_model(root / "ranker", {}), dev, keep)
    native["seconds"] = time.monotonic() - before
    report = {
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "host": platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "ranker": ranker,
        "data_identity": identity,
        "ranker_sha256": meta["ranker_sha256"],
        "npz_sha256": hashes,
        "source_sha256": {
            Path(p).name: train.sha(Path(p))
            for p in (__file__, train.__file__, wiki_policy.__file__)
        },
        "audited_dev_indices": keep,
        "scalar": scalar,
        "native": native,
        "seconds": time.monotonic() - start,
    }
    (out / "controls.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    run(args.data_dir, args.out_dir)
