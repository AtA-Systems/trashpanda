"""Offline NQ pilot for COG-EXP-021; reads pinned parquet, no remote calls."""

import argparse
import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path

PINS = Path(__file__).resolve().parents[1] / "reports/cognition/COG-EXP-021-inputs.json"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def rows(path, index, document=True):
    import pyarrow.parquet as pq

    pin = json.loads(PINS.read_bytes())["shards"][index]
    if path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
        raise ValueError("wrong shard")
    cols = ["title", "question", "short_answers", "long_answers"]
    if document:
        cols.append("document")
    for group in pq.ParquetFile(path).iter_batches(32, columns=cols):
        yield from group.to_pylist()


def clean(text):
    return " ".join(
        re.findall(
            r"\w+|[^\w\s]",
            re.sub(r"\[\s*\d+\s*\]", " ", unicodedata.normalize("NFKC", text)),
        )
    )


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def key(text):
    return " ".join(words(text))


def prose(p):
    return (
        15 <= len(p.split()) <= 210
        and any(c in p for c in ".!?")
        and "http" not in p
        and "Jump to :" not in p
    )


def eligible(x):
    q = x["question"].strip()
    t = x["title"].strip()
    if not key(t) or not 3 <= len(words(q)) <= 30:
        return "metadata"
    if len(x["long_answers"]) != 1 or len(x["short_answers"]) != 1:
        return "multiple"
    src = x["long_answers"][0].strip()
    if "\n" in src:
        return "not_paragraph"
    p = clean(src)
    a = clean(x["short_answers"][0])
    if not prose(p):
        return "length_or_prose"
    if not 1 <= len(words(a)) <= 12 or " " + key(a) + " " not in " " + key(p) + " ":
        return "unaligned_or_long"
    return {"title": t, "question": q, "answer": a, "passage": p}


def background(document):
    for paragraph in re.split(r"\s{2,}", document):
        if 60 <= len(paragraph) <= 1800:
            p = clean(paragraph)
            if prose(p):
                yield p


def index_db(passages):
    db = sqlite3.connect(":memory:")
    db.execute("create virtual table docs using fts5(title,body)")
    db.executemany(
        "insert into docs(rowid,title,body) values (?,?,?)",
        ((i, t, p) for i, (t, p) in enumerate(passages)),
    )
    return db


def search(db, tokens, limit=20):
    if not tokens:
        return []
    expr = " OR ".join('"' + w.replace('"', '""') + '"' for w in dict.fromkeys(tokens))
    return [
        x[0]
        for x in db.execute(
            "select rowid from docs where docs match ? order by bm25(docs,2.0,1.0),rowid limit ?",
            (expr, limit),
        )
    ]


def oracle(db, tokens, target):
    def rank(ws):
        res = search(db, ws)
        return res.index(target) + 1 if target in res else 21

    best = rank(tokens)
    for _ in range(min(3, len(tokens) - 1)):
        value, i = min(
            (rank(tokens[:i] + tokens[i + 1 :]), i) for i in range(len(tokens))
        )
        if value >= best:
            break
        tokens = tokens[:i] + tokens[i + 1 :]
        best = value
    return best


def route(local, call, read, select):
    """Small fake transport for pilot conformance; no answer correction."""
    if local is not None and select([local]) == 0:
        return read(local)
    try:
        hits = call()
    except OSError:
        return "transport_error"
    if not hits:
        return "empty"
    i = select(hits)
    if i is None:
        return "decline"
    if type(i) is not int or not 0 <= i < len(hits):
        raise ValueError("invalid reference")
    return read(hits[i])


def pilot(directory):
    start = time.monotonic()
    counter = Counter()
    questions = []
    titles = set()
    seen = set()
    pool = []
    extra = []
    for x in rows(directory / "0.parquet", 0):
        item = eligible(x)
        if isinstance(item, str):
            counter[item] += 1
            continue
        t = key(item["title"])
        q = key(item["question"])
        p = key(item["passage"])
        if t in titles or q in seen or p in seen:
            counter["duplicate"] += 1
            continue
        titles.add(t)
        seen.update([p, q])
        questions.append(item)
        pool.append((item["title"], item["passage"]))
        extra.append((item["title"], x["document"]))
        if len(questions) == 100:
            break
    if len(questions) != 100:
        raise ValueError("insufficient usable rows")
    for title, doc in extra:
        for p in background(doc):
            if len(pool) >= 2000:
                break
            if key(p) not in seen:
                pool.append((title, p))
                seen.add(key(p))
    db = index_db(pool)
    results = []
    audit = []
    for i, row in enumerate(questions):
        ws = words(row["question"])
        ids = search(db, ws)
        rank = ids.index(i) + 1 if i in ids else 21
        results.append([rank, oracle(db, ws, i)])
        if len(audit) < 50:
            for j in ids:
                title, p = pool[j]
                if title != row["title"] and key(row["answer"]) not in key(p):
                    audit.append([row["question"], row["answer"], title, p])
                    break
    if len(audit) != 50:
        raise ValueError("audit shortage")
    for name, items in [
        ("audit", audit),
        ("retired", {"questions": questions, "passages": pool}),
    ]:
        (directory / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False))
    result = {
        "inputs": sha(PINS),
        "sqlite": sqlite3.sqlite_version,
        "passages": len(pool),
        "questions": len(questions),
        "excluded": counter,
        "seconds": time.monotonic() - start,
        "retired_sha": sha(directory / "retired.json"),
        "audit_sha": sha(directory / "audit.json"),
        "ranks": results,
        "counts": [
            {"top1": sum(r == 1 for r in col), "top5": sum(r <= 5 for r in col)}
            for col in zip(*results, strict=True)
        ],
    }
    with (directory / "pilot.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print({k: v for k, v in result.items() if k != "ranks"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if (args.directory / "pilot.json").exists():
        raise FileExistsError("pilot already recorded")
    pilot(args.directory)
