"""S2J: train a verifier on frozen DensePhrases signals, never on raw text."""

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts import ms6_s2i as base

REPORT = base.REPORT.with_name("COG-EXP-020S2J.json")
FIT = 96
TEST = 24
SPLITS = ("fit", "names", "wording", "roles", "prior", "values")
ARMS = ("span", "context", "masked")
SEEDS = (11, 23, 47)
EPOCHS = 20


def names(i):
    # Every prefix belongs to a single family; change suffix and keep it distinct.
    prefix = (
        "Bal",
        "Cor",
        "Dal",
        "Fen",
        "Gar",
        "Hel",
        "Lor",
        "Mar",
        "Pel",
        "Ren",
        "Tor",
        "Zan",
    )[i // 10] + ("av", "en", "in", "or", "ul", "am", "es", "id", "om", "un")[i % 10]
    return prefix + "ia", prefix + "us"


def family(split, i):
    a, b = names(i)
    number = str(301 + i)
    date = f"{2050 + i // 12}-{1 + i % 12:02d}-{1 + (i * 5) % 27:02d}"
    order = i % 3
    noun = ("screws", "washers", "clips")[order]
    qty = [
        "How many {n} did {x} receive?",
        "How many {n} were delivered to {x}?",
        "What quantity of {n} did {x} get?",
    ][order]
    day = [
        "When did {x} register?",
        "What was the registration date for {x}?",
        "On what date did {x} register?",
    ][order]
    if split in ("wording", "roles"):
        qty = "What was the number of {n} given to {x}?"
        day = "Which day did {x} register on?"
    for reverse in (False, True):
        for swap in (False, True):
            x, y = (b, a) if swap else (a, b)
            lines = [f"{x} received {number} {noun}.", f"{y} registered on {date}."]
            if order == 1:
                lines = [
                    f"{number} {noun} were delivered to {x}.",
                    f"The registration date for {y} was {date}.",
                ]
            if order == 2:
                lines = [
                    f"{x} was given {number} {noun}.",
                    f"{y} completed registration on {date}.",
                ]
            if split == "roles":
                lines = [
                    f"To {x}, {y} handed {number} {noun}.",
                    f"On {date}, {y} registered while {x} waited.",
                ]
            doc = " ".join(lines[::-1] if reverse else lines)
            for who in (a, b):
                yield doc, qty.format(n=noun, x=who), number if who == x else None
                yield doc, day.format(x=who), date if who == y else None


def panel():
    for split in SPLITS[:4]:
        for i in range(FIT) if split == "fit" else range(FIT, FIT + TEST):
            for doc, q, gold in family(split, i):
                yield split, i, doc, q, gold
    for w, task, i, q, docs, gold, _ in base.cases():
        if w == "new" and task == "swap":
            yield "prior", i, docs[0], q, gold
            yield "prior", i, docs[1], q, None
    for w, task, i, q, docs, gold, _ in base.cases():
        if w == "new" and task != "swap":
            yield "values", (task, i), docs[0], q, gold


def digest(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def features(root, out, rows):
    from transformers import BertTokenizer

    for pin in json.loads(base.PINS.read_bytes()).values():
        for name, sha in pin["files"].items():
            if base.e.digest(root / name) != sha:
                raise ValueError("wrong model inputs")
    tok = BertTokenizer(vocab=str(root / "vocab.txt"), do_lower_case=False)
    if len(tok) != 28996 or tok("Alice")["input_ids"] != [101, 4953, 102]:
        raise ValueError("bad tokenizer")
    state = torch.load(
        root / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True
    )
    docs = list(dict.fromkeys(r[2] for r in rows))
    states = base.encode(root, state, tok, base.ENCODERS[0], docs)
    print("sealed", len(docs), "documents", flush=True)
    questions = list(dict.fromkeys(r[3] for r in rows))
    keys = [base.encode(root, state, tok, key, questions) for key in base.ENCODERS[1:]]
    del state
    pos = {text: i for i, text in enumerate(docs)}
    qid = {text: i for i, text in enumerate(questions)}
    ids = []
    predictions = []
    for _, _, text, q, _ in rows:
        h, off = states[text]
        s, t = [(h @ d[q]).tolist() for d in keys]
        score, a, b = max(
            (s[i] + t[j], -i, -j)
            for i in range(len(off))
            for j in range(i, min(i + base.LIMIT, len(off)))
        )
        span = text[off[-a][0] : off[-b][1]]
        if not span or not torch.isfinite(torch.tensor(score)):
            raise ValueError("invalid span")
        ids.append([pos[text], qid[q], -a, -b])
        predictions.append([span, score])
    data = {
        "docs": [states[d][0] for d in docs],
        "q": torch.stack([torch.cat([k[q] for k in keys]) for q in questions]),
        "ids": torch.tensor(ids),
        "predictions": predictions,
        "panel": digest(rows),
    }
    with (out / "cache.pt").open("xb") as fp:
        torch.save(data, fp)
    return data


def tensors(raw):
    ids = raw["ids"]
    train = ids[: FIT * 16]
    q = raw["q"]
    docs = raw["docs"]
    h = nn.utils.rnn.pad_sequence(docs, batch_first=True)
    mask = (
        torch.arange(h.size(1))[None, :] < torch.tensor(list(map(len, docs)))[:, None]
    )
    p = train[:, 0].unique()
    center = h[p].sum((0, 1)) / mask[p].sum()
    h = F.normalize(h - center, dim=-1) * 768**0.5
    h[~mask] = 0
    q = q - q[train[:, 1].unique()].mean(0)
    q = F.normalize(q.view(-1, 2, 768), dim=-1).flatten(1) * 768**0.5
    return h, mask, q, ids


class Verifier(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.question = nn.Linear(1536, 48)
        self.answer = nn.Linear(1536, 48)
        if arm != "span":
            self.tokens = nn.Linear(768, 96)
        self.read = nn.Sequential(
            nn.Linear(144 if arm == "span" else 288, 48), nn.GELU(), nn.Linear(48, 1)
        )

    def forward(self, h, valid, q, a, b):
        n = torch.arange(len(q))
        u = self.question(q)
        v = self.answer(torch.cat((h[n, a], h[n, b]), 1))
        if self.arm == "masked":
            v = torch.zeros_like(v)
        parts = [u, v, u * v]
        if self.arm != "span":
            if self.arm == "masked":
                idx = torch.arange(h.size(1))[None, :]
                valid = valid & ((idx < a[:, None]) | (idx > b[:, None]))
            k, val = self.tokens(h).chunk(2, -1)
            weights = (
                torch.einsum(
                    "bhd,bthd->bht",
                    (u + v).reshape(-1, 4, 12),
                    k.unflatten(-1, (4, 12)),
                )
                / 12**0.5
            )
            att = weights.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
            z = torch.einsum("bht,bthd->bhd", att, val.unflatten(-1, (4, 12))).flatten(
                1
            )
            parts.extend([z, z * u, z * v])
        return self.read(torch.cat(parts, 1)).flatten()


def forward(net, data, ix):
    h, mask, q, ids = data
    p, j, a, b = ids[ix].T
    return net(h[p], mask[p], q[j], a, b)


def fit(data, y, arm, seed):
    torch.manual_seed(seed)
    net = Verifier(arm)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(EPOCHS):
        total = 0.0
        for ix in torch.randperm(len(y), generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(forward(net, data, ix), y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / len(y))
    with torch.no_grad():
        logits = torch.cat(
            [forward(net, data, ix) for ix in torch.arange(len(data[-1])).split(64)]
        )
    if not logits.isfinite().all():
        raise ValueError("invalid logit")
    return {
        "parameters": sum(x.numel() for x in net.parameters()),
        "losses": losses,
        "logits": logits.tolist(),
    }


def threshold(scores, labels):
    # Largest threshold among ties, accepting strictly above it.
    order = sorted(zip(scores, labels, strict=True))
    correct = sum(labels)
    best = (correct, order[0][0] - 1.0)
    for j, (s, label) in enumerate(order):
        correct += 1 - 2 * int(label)
        if j + 1 == len(order) or order[j + 1][0] != s:
            best = max(best, (correct, s))
    return best[1]


def counts(rows, predictions, logits):
    out = {}
    for split in SPLITS:
        groups = {}
        n = exact = retain = reject = wrong = negative = 0
        for (s, i, text, _, gold), (span, _), logit in zip(
            rows, predictions, logits, strict=True
        ):
            if split != s:
                continue
            if not span or span not in text:
                raise ValueError("invalid prediction")
            accept = logit > 0
            n += 1
            negative += gold is None
            exact += gold == span
            retain += accept and span == gold
            reject += not accept and gold is None
            wrong += accept and span != gold
            ok = (accept and span == gold) or (not accept and gold is None)
            groups[i] = groups.get(i, True) and ok
        out[split] = [n, negative, exact, retain, reject, wrong, sum(groups.values())]
    return out


def verify(result):
    rows = list(panel())
    pred = result["predictions"]
    n = FIT * 16
    if digest(rows) != result["panel"] or not 0 < result["seconds"] < 1800:
        raise ValueError("invalid receipt")
    prior = [p[0] for p in pred[n + TEST * 48 :]]
    old = json.loads(base.REPORT.read_bytes())["predictions"]
    if prior != [p[0] for group in old[192:320] + old[:192] for p in group]:
        raise ValueError("S2I extraction mismatch")
    cut = threshold(
        [s for _, s in pred[:n]],
        [g == p[0] for (*_, g), p in zip(rows[:n], pred[:n], strict=True)],
    )
    if result["cut"] != cut:
        raise ValueError("threshold drift")
    for key in ["score", *[f"{a}-{s}" for a in ARMS for s in SEEDS]]:
        r = result["models"][key]
        logits = [score - cut for _, score in pred] if key == "score" else r["logits"]
        if r["counts"] != counts(rows, pred, logits):
            raise ValueError("metric drift")
        print(key, r["counts"])


def run(root, out):
    import transformers

    torch.manual_seed(11)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    rows = list(panel())
    raw = features(root, out, rows)
    pred = raw["predictions"]
    result = {
        "panel": digest(rows),
        "predictions": pred,
        "cache": base.e.digest(out / "cache.pt"),
        "documents": len(raw["docs"]),
        "questions": len(raw["q"]),
        "encoding_seconds": time.monotonic() - start,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cpu": platform.machine(),
    }
    print("cache complete", result["encoding_seconds"], flush=True)
    n = FIT * 16
    labels = [r[-1] == p[0] for r, p in zip(rows[:n], pred[:n], strict=True)]
    cut = threshold([s for _, s in pred[:n]], labels)
    result["cut"] = cut
    result["models"] = {
        "score": {"counts": counts(rows, pred, [s - cut for _, s in pred])}
    }
    data = tensors(raw)
    y = torch.tensor(labels, dtype=torch.float32)
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            r = fit(data, y, arm, seed)
            r["counts"] = counts(rows, pred, r["logits"])
            result["models"][key] = r
            print(key, "complete", flush=True)
    result["seconds"] = time.monotonic() - start
    result["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    base.e.save(out / "result.json", result)
    verify(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=2, type=Path)
    args = p.parse_args()
    if args.run:
        run(*args.run)
    else:
        verify(json.loads(REPORT.read_bytes()))
