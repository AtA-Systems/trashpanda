"""S2G: identify the explicitly named subject, without passages or span markers."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import ms6_s2e as e
from scripts import ms6_s2f as f

RECEIPT = e.PINS.with_name("COG-EXP-020S2G.json")
TASKS = ("quantity", "date")
SPLITS = ("fit", "familiar", "new")


def strings(lang, split):
    first, last = (0, e.FIT) if split == "fit" else (e.FIT, e.FIT + e.TEST)
    names = [e.nonce(i) for i in range(first * 2, last * 2)]
    form = f.familiar if split == "familiar" else e.questions
    qs = [q for t in TASKS for i in range(first, last) for q in form(lang, t, i)]
    if any(
        [s for s in names if s in q] != [names[j % len(names)]]
        for j, q in enumerate(qs)
    ):
        raise ValueError("ambiguous lexical target")
    return qs, names


def source(root, lang, added):
    path = root / f"{lang}.pt"
    if e.digest(path) != json.loads(f.PARENT.read_bytes())["cache"][lang]["cache"]:
        raise ValueError("invalid cache")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    extra, ids, _ = f.inventory(lang)
    if len(added) != len(extra):
        raise ValueError("wrong extension")
    vectors = raw["queries"] + added
    for row, (_, q, (a, b), _) in zip(
        raw["indices"].tolist(), e.panel(lang), strict=True
    ):
        if row[1:4] != [ids[q], ids[a], ids[b]]:
            raise ValueError("inventory mismatch")
    return {
        split: tuple(
            [vectors[ids[s]].float() for s in group] for group in strings(lang, split)
        )
        for split in SPLITS
    }


def pack(xs, token, center):
    values = [(x if token else x.mean(0, keepdim=True)) - center for x in xs]
    h = torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
    mask = (
        torch.arange(h.size(1))[None, :] < torch.tensor(list(map(len, values)))[:, None]
    )
    return h, mask


def scores(data, layer):
    (question, qmask), (names, nmask) = data
    q = F.normalize(layer(question), dim=-1)
    n = F.normalize(layer(names), dim=-1)
    # For every candidate token take its strongest query match, then average.
    sim = torch.einsum("qtd,nsd->qnts", q, n)
    best = sim.masked_fill(~qmask[:, None, :, None], -torch.inf).max(2).values
    return (best * nmask).sum(-1) / nmask.sum(-1)


def summarize(sim):
    if not torch.isfinite(sim).all() or sim.size(0) != sim.size(1) * 2:
        raise ValueError("invalid similarity")
    idx = torch.arange(sim.size(0))
    target = idx % sim.size(1)
    correct = sim[idx, target]
    partner = sim[idx, target ^ 1]
    # Pessimistic ties, independent of the ordering of candidates.
    rank = (sim >= correct[:, None]).sum(1)
    return {"rank": rank.tolist(), "margin": (correct - partner).tolist()}


def diagnostic(split):
    q, n = split
    means = [torch.stack([x.mean(0) for x in group]) for group in (q, n)]
    dq, dn = [m[::2] - m[1::2] for m in means]
    return F.cosine_similarity(dq, dn.repeat(2, 1)).tolist()


def run_lang(raw):
    centers = [
        torch.stack([x.mean(0) for x in stream]).mean(0) for stream in raw["fit"]
    ]
    out = {"difference": {s: diagnostic(raw[s]) for s in SPLITS}, "arms": {}}
    for arm, token, both in [
        ("mean", False, False),
        ("token", True, False),
        ("both", True, True),
    ]:
        data = {
            s: tuple(
                pack(group, flag, center)
                for group, flag, center in zip(
                    raw[s], (token, both), centers, strict=True
                )
            )
            for s in SPLITS
        }
        for seed in (None,) if both else (None, *e.SEEDS):
            layer = torch.nn.Identity()
            losses = []
            if seed is not None:
                torch.manual_seed(seed)
                layer = torch.nn.Linear(768, 64, bias=False)
                opt = torch.optim.AdamW(layer.parameters(), lr=0.001, weight_decay=0.01)
                y = torch.arange(e.FIT * 2).repeat(2)
                for _ in range(60):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(scores(data["fit"], layer) * 16, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        layer.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    losses.append(float(loss.detach()))
            with torch.no_grad():
                out["arms"][f"{arm}-{seed or 0}"] = {
                    "losses": losses,
                    "results": {s: summarize(scores(data[s], layer)) for s in SPLITS},
                }
    return out


def metrics(row):
    ranks = torch.tensor(row["rank"])
    m = torch.tensor(row["margin"])
    return [
        int((ranks == 1).sum()),
        int((m > 0).sum()),
        int((m.view(-1, 2) > 0).all(1).sum()),
        round(float(ranks.float().reciprocal().mean()), 4),
    ]


def check(data):
    if not 0 < data["end"] - data["start"] < 900:
        raise ValueError("duration")
    for lang in e.LANGS:
        d = data[lang]
        arms = d["arms"]
        if set(arms) != {"both-0"} | {
            f"{a}-{n}" for a in ("mean", "token") for n in (0, *e.SEEDS)
        }:
            raise ValueError("arms")
        print(
            lang,
            "difference",
            [(s, sum(v > 0 for v in d["difference"][s])) for s in SPLITS],
        )
        for name, arm in arms.items():
            if len(arm["losses"]) != (0 if name.endswith("-0") else 60):
                raise ValueError("loss history")
            for s in SPLITS:
                size = len(strings(lang, s)[1])
                r = arm["results"][s]
                if not (
                    len(r["rank"]) == len(r["margin"]) == 2 * size
                    and all(1 <= k <= size for k in r["rank"])
                    and all(abs(m) <= 2.001 for m in r["margin"])
                ):
                    raise ValueError("scores")
            print(name, *[metrics(arm["results"][s]) for s in SPLITS])


def run(root, model_dir, out):
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    result = {
        "start": time.time(),
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    model, tok = e.load(model_dir)
    added = {lang: e.encode(model, tok, f.inventory(lang)[0]) for lang in e.LANGS}
    del model, tok
    for lang in e.LANGS:
        result[lang] = run_lang(source(root, lang, added[lang]))
    result["end"] = time.time()
    check(result)
    e.save(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=3, type=Path)
    args = p.parse_args()
    if args.run:
        run(*args.run)
    else:
        check(json.loads(RECEIPT.read_bytes()))
