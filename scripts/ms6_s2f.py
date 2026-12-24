"""One-seed paired S2E diagnostic. No changes to the frozen S2E runner."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import ms6_s2e as e

PARENT = e.PINS.with_name("COG-EXP-020S2E.json")
SEED = 11
N = e.FIT * 10 * len(e.TASKS)


def familiar(lang, task, i):
    return tuple(
        q.replace(e.nonce(j), e.nonce(2 * i + j))
        for j, q in enumerate(e.questions(lang, task, 0))
    )


def inventory(lang):
    vocab = dict.fromkeys(s for _, q, opts, _ in e.panel(lang) for s in (q, *opts))
    held = [
        q
        for t in e.TASKS
        for i in range(e.FIT, e.FIT + e.TEST)
        for q in familiar(lang, t, i) * 5
    ]
    extra = list(dict.fromkeys(q for q in held if q not in vocab))
    ids = {s: i for i, s in enumerate([*vocab, *extra])}
    return extra, ids, torch.tensor([ids[q] for q in held])


class Diagnostic(e.Receiver):
    biased = True

    def forward(self, h, valid, q, opts):
        # S2E Receiver.forward with a switch on only the additive attention bias.
        question = q[:, None, :].expand_as(opts)
        query = self.query(torch.cat([question, opts], -1))
        k, v = self.kv(h).chunk(2, -1)
        weights = (
            torch.einsum(
                "bchd,bthd->bcht",
                query.unflatten(-1, (4, 16)),
                k.unflatten(-1, (4, 16)),
            )
            / 4
        )
        os = (opts @ h.transpose(1, 2)) / h.size(-1)
        qs = (question @ h.transpose(1, 2)) / h.size(-1)
        if self.biased:
            weights = weights + 8 * torch.stack([os, qs, os + qs, 0 * os], 2)
        attn = weights.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        context = torch.einsum(
            "bcht,bthd->bchd", attn, v.unflatten(-1, (4, 16))
        ).flatten(2)
        match = torch.stack(
            [(attn[:, :, 0] * os).sum(-1), (attn[:, :, 1] * qs).sum(-1)], -1
        )
        logits = self.read(
            torch.cat([query, context, query * context, match], -1)
        ).squeeze(-1)
        return F.pad(logits, (0, 1))


def score(pred, lang, split):
    fit = split == "fit"
    size = e.FIT if fit else e.TEST
    allrows = list(e.panel(lang))
    rows = allrows[:N] if fit else allrows[N:]
    if set(pred) - set("012") or len(pred) != len(rows):
        raise ValueError("bad predictions")
    by = {}
    for t, task in enumerate(e.TASKS):
        start = t * 10 * size
        groups = [pred[j : j + 10] for j in range(start, start + 10 * size, 10)]
        hits = [
            [int(c) == rows[start + i * 10 + j][3] for j, c in enumerate(g)]
            for i, g in enumerate(groups)
        ]
        by[task] = [
            sum(map(sum, hits)),
            sum(all(r[:6]) for r in hits),
            sum(g[j] == g[j + 1] for g in groups for j in (0, 2, 4)),
            sum(r[j] for r in hits for j in (6, 9)),
            sum(r[j] for r in hits for j in (7, 8)),
            sum(r[j] and r[j + 1] for r in hits for j in (0, 2, 4)),
        ]
    return by


def geometry(q, rows, ids):
    result = {}
    names = q[[ids[e.nonce(i)] for i in range(2 * e.FIT, 2 * (e.FIT + e.TEST))]]
    for t, task in enumerate(e.TASKS):
        pairs = q[rows.view(5, e.TEST, 5, 2, 5)[t, :, 0, :, 1]]
        d = {
            "cosine": (F.cosine_similarity(pairs[:, 0], pairs[:, 1])).tolist(),
            "identical": int((pairs[:, 0] == pairs[:, 1]).all(-1).sum()),
        }
        if task in ("quantity", "date"):
            sim = F.normalize(pairs.flatten(0, 1)) @ F.normalize(names).T
            target = torch.arange(len(names))
            d["nearest"] = sim.argmax(1).tolist()
            d["paired_margin"] = (sim.diag() - sim[target, target ^ 1]).tolist()
        result[task] = d
    return result


def fit(data, splits, biased):
    start = time.monotonic()
    torch.manual_seed(SEED)
    net = Diagnostic()
    net.biased = biased
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    losses = []
    for _ in range(16):
        total = 0.0
        for ix in torch.randperm(N).split(64):
            batch = splits["fit"][ix]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(e.infer(net, data, batch), batch[:, -1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / N)
    net.eval()
    pred = {k: e.predict(net, data, v) for k, v in splits.items()}
    return {"pred": pred, "losses": losses, "seconds": time.monotonic() - start}


def check(result):
    parent = json.loads(PARENT.read_bytes())
    for lang in e.LANGS:
        r = result[lang]
        old = next(
            x
            for x in parent["fits"]
            if x["arm"] == "full" and x["seed"] == SEED and x["fit"] == lang
        )
        if (
            r["baseline"]["pred"]["new"] != old["scores"][lang]["pred"]
            or r["baseline"]["losses"] != old["losses"]
        ):
            raise ValueError("S2E replay mismatch")
        for key in ("baseline", "unbiased"):
            for split in ("fit", "familiar", "new"):
                by = score(r[key]["pred"][split], lang, split)
                print(
                    lang,
                    key,
                    split,
                    [sum(col) for col in zip(*by.values(), strict=True)],
                    "quantity/date",
                    list(by.values())[-2:],
                )
        for split in ("familiar", "new"):
            for task in ("quantity", "date"):
                x = r["geometry"][split][task]
                print(
                    lang,
                    split,
                    task,
                    "cosine",
                    round(sum(x["cosine"]) / e.TEST, 4),
                    "paired",
                    sum(m > 0 for m in x["paired_margin"]),
                    "nearest",
                    sum(i == j for i, j in enumerate(x["nearest"])),
                )


def run(root, model_dir, out):
    import transformers

    start = time.time()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    model, tok = e.load(model_dir)
    extra = {}
    for lang in e.LANGS:
        extra[lang] = torch.stack(
            [x.float().mean(0) for x in e.encode(model, tok, inventory(lang)[0])]
        )
    del model, tok
    result = {
        "start": start,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "transformers": transformers.__version__,
        "cpu": platform.machine(),
        "seed": SEED,
    }
    parent = json.loads(PARENT.read_bytes())
    for lang in e.LANGS:
        if e.digest(root / f"{lang}.pt") != parent["cache"][lang]["cache"]:
            raise ValueError("wrong source cache")
        h, mask, q, rows = e.tensors(root, lang)
        p = rows[:N, 0].unique()
        center = h[p].sum((0, 1)) / mask[p].sum()
        data = e.prepare((h, mask, torch.cat([q, extra[lang]]), rows), "full", center)
        _, ids, questions = inventory(lang)
        fam = rows[N:].clone()
        fam[:, 1] = questions
        splits = {"fit": rows[:N], "familiar": fam, "new": rows[N:]}
        r = {
            "geometry": {
                k: geometry(data[2], splits[k], ids) for k in ("familiar", "new")
            }
        }
        for key in ("baseline", "unbiased"):
            r[key] = fit(data, splits, key == "baseline")
            e.save(out / f"{lang}-{key}.json", r[key])
            print(lang, key, "done", flush=True)
        result[lang] = r
    result["end"] = time.time()
    check(result)
    e.save(out / "receipt.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=3, type=Path, metavar=("S2E", "MODEL", "OUT"))
    args = parser.parse_args()
    if args.run:
        run(*args.run)
    else:
        check(json.loads(PARENT.with_name("COG-EXP-020S2F.json").read_bytes()))
