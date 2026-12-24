"""Create private training and development views; no held-out questions or HTTP."""

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts.ms7_data import PINS, background, eligible, key, rows, sha, words

RANKER = PINS.with_name("COG-EXP-021-ranker.json")
TARGETS = {"dev": (2000, 10000), "train": (40000, 200000)}


def hashkey(s):
    return hashlib.blake2b(s.encode(), digest_size=12).digest()


def subject(t):
    return key(re.sub(r"\s*\([^()]*\)\s*$", "", t)) or key(t)


def fp(text):
    # Shared long prefix, middle or suffix flags copied and lightly edited paragraphs.
    w = words(text)
    width = min(16, len(w))
    return {
        hashkey(" ".join(w[i : i + width]))
        for i in (0, (len(w) - width) // 2, len(w) - width)
    }


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, separators=(",", ":"))


def collect(root, retired):
    start = time.monotonic()
    tok = Tokenizer.from_file(str(root / "ranker/tokenizer.json"))
    for name, pin in json.loads(RANKER.read_bytes())["sha256"].items():
        if sha(root / "ranker" / name) != pin:
            raise ValueError("ranker pin")
    if (
        sha(retired)
        != json.loads(PINS.with_name("COG-EXP-021-pilot.json").read_bytes())[
            "retired_sha"
        ]
    ):
        raise ValueError("pilot digest")
    pilot = json.loads(retired.read_bytes())
    titles = {subject(t) for t, p in pilot["passages"]}
    seen = {key(x["question"]) for x in pilot["questions"]}
    prints = set()
    for _, p in pilot["passages"]:
        prints.update(fp(p))
    eligible_rows = []
    drop = Counter()
    used = {}
    count = 0
    for i in range(9):
        for x in rows(root / f"{i}.parquet", i, False):
            count += 1
            a = eligible(x)
            if isinstance(a, str):
                drop[a] += 1
                continue
            t = subject(a["title"])
            q = key(a["question"])
            p = a["passage"]
            if t in titles or q in seen:
                drop["retired_or_duplicate"] += 1
                continue
            if (
                len(encode(tok, p)) > 188
                or len(encode(tok, a["title"])) > 24
                or len(encode(tok, a["question"])) > 40
            ):
                drop["token_limits"] += 1
                continue
            h = hashkey(p)
            if h not in used:
                marks = fp(p)
                if marks & prints:
                    drop["overlap"] += 1
                    continue
                prints.update(marks)
                used[h] = t
            if used[h] != t:
                drop["other_title"] += 1
                continue
            eligible_rows.append(a)
            seen.add(q)
    random.Random(711).shuffle(eligible_rows)
    selected = {part: [] for part in TARGETS}
    by_topic = {}
    docs = {part: {} for part in TARGETS}
    for a in eligible_rows:
        t = subject(a["title"])
        part = "dev" if int.from_bytes(hashkey(t), "big") % 16 == 0 else "train"
        if len(selected[part]) >= TARGETS[part][0]:
            continue
        by_topic[t] = part
        selected[part].append(a)
        docs[part][a["passage"]] = a["title"]
    print(
        count,
        drop,
        len(eligible_rows),
        {k: len(v) for k, v in selected.items()},
        flush=True,
    )
    if any(len(selected[k]) < v[0] for k, v in TARGETS.items()):
        raise ValueError("question shortage")
    # Draw background from those subjects only. No example in one split can supply a document to the other.
    done = set()
    for i in range(9):
        if all(len(docs[k]) >= v[1] for k, v in TARGETS.items()):
            break
        for x in rows(root / f"{i}.parquet", i):
            t = subject(x["title"])
            part = by_topic.get(t)
            if (
                not part
                or t in done
                or len(docs[part]) >= TARGETS[part][1]
                or len(encode(tok, x["title"])) > 24
            ):
                continue
            done.add(t)
            n = 0
            for p in background(x["document"]):
                if "edit ]" in p or "Wikipedia" in p or "Retrieved " in p:
                    continue
                marks = fp(p)
                if marks & prints or len(encode(tok, p)) > 188:
                    continue
                docs[part][p] = x["title"]
                prints.update(marks)
                n += 1
                if n >= 15 or len(docs[part]) >= TARGETS[part][1]:
                    break
        print("passages", i, {k: len(v) for k, v in docs.items()}, flush=True)
    for part, (n, m) in TARGETS.items():
        if len(docs[part]) != m:
            raise ValueError("passage shortage")
        passages = [(t, p) for p, t in docs[part].items()]
        random.Random(712).shuffle(passages)
        write(root / f"{part}.json", {"items": selected[part], "passages": passages})
    write(
        root / "collection.json",
        {
            "rows": count,
            "excluded": drop,
            "eligible": len(eligible_rows),
            "seconds": time.monotonic() - start,
            "splits": {
                k: {
                    "questions": len(v),
                    "passages": len(docs[k]),
                    "subjects": sum(a == k for a in by_topic.values()),
                    "sha256": sha(root / f"{k}.json"),
                }
                for k, v in selected.items()
            },
        },
    )


def features(q, title, body, rank, score, top):
    a = set(q)
    b = set(body)
    t = set(title)
    overlap = a & b
    pairs = set(itertools.pairwise(q))
    denom = max(1, len(a))
    local = rank is None
    return [
        len(overlap) / denom,
        len(a & t) / denom,
        len(a & t) / max(1, len(t)),
        len(overlap) / max(1, len(b)),
        len(overlap) / max(1, len(a | b)),
        len(pairs.intersection(itertools.pairwise(body))) / max(1, len(pairs)),
        len(q) / 40,
        len(title) / 24,
        len(body) / 210,
        float(bool(a & t)),
        float(any(w.isnumeric() for w in body)),
        float(any(w.isnumeric() for w in overlap)),
        float(local),
        0 if local else 1 / (rank + 1),
        0 if local else score / max(top, 1e-9),
        0 if local else math.log1p(score) / 8,
    ]


def make_views(root, part):
    from scripts.ms7_rank import rank

    start = time.monotonic()
    source = json.loads((root / f"{part}.json").read_bytes())
    items = source["items"]
    ps = source["passages"]
    n = len(items)
    pos = {p: i for i, (_, p) in enumerate(ps)}
    targets = [pos[a["passage"]] for a in items]
    result = rank(ps, [a["question"] for a in items], targets)
    print("ranked", part, time.monotonic() - start, flush=True)
    tok = Tokenizer.from_file(str(root / "ranker/tokenizer.json"))
    qs = np.zeros((n, 42), dtype=np.int32)
    docs = np.zeros((len(ps), 214), dtype=np.int32)
    for i, (t, p) in enumerate(ps):
        tokens = encode(tok, t) + [102] + encode(tok, p) + [102]
        docs[i, : len(tokens)] = tokens
    refs = np.zeros((n, 4, 5), dtype=np.int32)
    scalars = np.zeros((n, 4, 5, 16), dtype=np.float32)
    labels = np.zeros((n, 4), dtype=np.int64)
    ranks = []
    rng = random.Random(719)
    audit = []
    fallback = 0
    for i, (a, choices, y) in enumerate(zip(items, result, targets, strict=True)):
        tokens = [101] + encode(tok, a["question"]) + [102]
        qs[i, : len(tokens)] = tokens
        q = words(a["question"])
        alias = " " + key(a["answer"]) + " "
        scores = dict(choices)
        neg = []
        ranks.append(
            next((j + 1 for j, (idx, _) in enumerate(choices[:20]) if idx == y), 21)
        )
        for j, _ in choices[:20]:
            if j != y and alias not in " " + key(ps[j][1]) + " ":
                neg.append(j)
            if len(neg) == 5:
                break
        while len(neg) < 5:
            j = rng.randrange(len(ps))
            if j not in scores and alias not in " " + key(ps[j][1]) + " ":
                scores[j] = 0.0
                neg.append(j)
                fallback += 1
        cand = neg[:4] + [y]
        cand.sort(key=lambda j: (-scores[j], j))
        missing = neg[:]
        cache = {}
        for v, ids in enumerate(([y], [neg[0]], cand, missing)):
            top = max(scores[j] for j in ids)
            labels[i, v] = ids.index(y) if y in ids else len(ids)
            for slot, j in enumerate(sorted(ids, key=lambda _: rng.random())):
                if j == y:
                    labels[i, v] = slot
                if j not in cache:
                    cache[j] = tuple(words(s) for s in ps[j])
                refs[i, v, slot] = j
                scalars[i, v, slot] = features(
                    q, *cache[j], ids.index(j) if v >= 2 else None, scores[j], top
                )
        if part == "dev" and i < 200:
            audit.append([i, a["question"], a["answer"], ps[y], *[ps[j] for j in neg]])
    if audit:
        write(root / "audit.json", audit)
    path = root / f"{part}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, q=qs, docs=docs, refs=refs, x=scalars, y=labels)
    stats = {
        "sha256": sha(path),
        "size": path.stat().st_size,
        "questions": n,
        "fallback": fallback,
        "top1": ranks.count(1),
        "top5": sum(x <= 5 for x in ranks),
        "seconds": time.monotonic() - start,
    }
    print(stats, flush=True)
    write(root / f"{part}-stats.json", stats)


def verify(root, retired):
    pilot = json.loads(retired.read_bytes())
    seen = {subject(t) for t, p in pilot["passages"]}
    qs = {key(x["question"]) for x in pilot["questions"]}
    marks = set()
    for _, p in pilot["passages"]:
        marks.update(fp(p))
    collection = json.loads((root / "collection.json").read_bytes())
    for part, (n, m) in TARGETS.items():
        data = root / f"{part}.json"
        archive = root / f"{part}.npz"
        if (
            sha(data) != collection["splits"][part]["sha256"]
            or sha(archive)
            != json.loads((root / f"{part}-stats.json").read_bytes())["sha256"]
        ):
            raise ValueError("digest")
        src = json.loads(data.read_bytes())
        ps = src["passages"]
        items = src["items"]
        titles = {subject(t) for t, p in ps}
        questions = {key(x["question"]) for x in items}
        if len(ps) != m or len(questions) != n or titles & seen or questions & qs:
            raise ValueError("split")
        seen.update(titles)
        qs.update(questions)
        for _, text in ps:
            sig = fp(text)
            if sig & marks:
                raise ValueError("passage overlap")
            marks.update(sig)
        with np.load(archive) as a:
            q, d, r, x, y = [a[k] for k in ["q", "docs", "refs", "x", "y"]]
        if (
            q.shape != (n, 42)
            or d.shape != (m, 214)
            or r.shape != (n, 4, 5)
            or x.shape != (n, 4, 5, 16)
            or y.shape != (n, 4)
        ):
            raise ValueError("shape")
        if not (
            np.isfinite(x).all()
            and r.min() >= 0
            and r.max() < m
            and q.min() >= 0
            and d.min() >= 0
            and q.max() < 30522
            and d.max() < 30522
        ):
            raise ValueError("payload")
        if not (
            (y[:, 0] == 0).all()
            and (y[:, 1] == 1).all()
            and (y[:, 3] == 5).all()
            and (y[:, 2] >= 0).all()
            and (y[:, 2] < 5).all()
        ):
            raise ValueError("actions")
        for i, a in enumerate(items):
            positive = r[i, 0, 0]
            neg = set(r[i, 3])
            support = set(r[i, 2])
            if (
                ps[positive][1] != a["passage"]
                or len(neg) != 5
                or len(support) != 5
                or positive in neg
                or r[i, 2, y[i, 2]] != positive
                or r[i, 1, 0] not in neg
                or support - neg != {positive}
            ):
                raise ValueError("views")
        print(part, len(questions), len(titles), len(ps), "verified")
        del src, items, ps, d, x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["collect", "train", "dev", "verify"])
    p.add_argument("--retired", type=Path)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.root, args.retired)
    elif args.stage == "verify":
        verify(args.root, args.retired)
    else:
        make_views(args.root, args.stage)
