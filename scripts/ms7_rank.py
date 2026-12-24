"""Offline batched equivalent of ms7_data.search(db, words(question))."""

import ctypes
import sqlite3
import subprocess
from array import array
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ms7_data import words


def _queries(db, questions):
    # Deduplicate *before* unicode61 normalization, just like the OR expression.
    queries = [list(dict.fromkeys(words(q))) for q in questions]
    unique = list(dict.fromkeys(w for query in queries for w in query))
    db.execute("create virtual table tokens using fts5(word,content='')")
    db.executemany("insert into tokens(rowid,word) values (?,?)", enumerate(unique))
    db.execute("create virtual table vocab using fts5vocab(tokens,instance)")
    normalized = {}
    for i, term in db.execute("select doc,term from vocab"):
        word = unique[i]
        # A Python word can be a multi-token phrase to SQLite's older Unicode tables.
        normalized[word] = None if word in normalized else term
    return queries, normalized


def _postings(db, passages, wanted):
    db.execute("create virtual table docs using fts5(title,body,content='')")
    db.executemany(
        "insert into docs(rowid,title,body) values (?,?,?)",
        ((i, t, b) for i, (t, b) in enumerate(passages)),
    )
    db.commit()
    db.execute("create virtual table instances using fts5vocab(docs,instance)")
    lengths = [0] * len(passages)
    starts, docs, freq = array("I"), array("I"), array("I")
    ids = {}
    previous, keep, last = None, False, -1
    # FTS5 streams instances in term, rowid, column, position order. Count all
    # positions for length, but keep just one posting per wanted (term, rowid).
    for term, doc, col in db.execute(
        "select term,doc,col from instances order by term"
    ):
        lengths[doc] += 1
        if term != previous:
            previous = term
            keep = term in wanted
            last = -1
            if keep:
                ids[term] = len(starts)
                starts.append(len(docs))
        if keep:
            weight = 2 if col == "title" else 1
            if doc != last:
                docs.append(doc)
                freq.append(weight)
                last = doc
            else:
                freq[-1] += weight
    starts.append(len(docs))
    return ids, (array("I", lengths), starts, docs, freq)


def _phrase_search(db, query, positive):
    expr = " OR ".join(f'"{w}"' for w in query)
    sql = "select rowid,-bm25(docs,2.0,1.0) from docs where docs match ?"
    hits = db.execute(sql + " order by 2 desc,rowid limit 20", (expr,)).fetchall()
    if positive >= 0 and all(i != positive for i, _ in hits):
        hit = db.execute(sql + " and rowid=?", (expr, positive)).fetchone()
        hits.append(hit or (positive, 0.0))
    return hits


def _score(tmp, postings, offsets, tokens, positives):
    lib = tmp / "rank.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    score = ctypes.CDLL(str(lib)).score
    score.argtypes = [ctypes.c_uint32] * 3 + [ctypes.c_void_p] * 9
    # Up to 20 hits, one optional support and a -1 terminator per question.
    count = len(positives)
    ids = array("i", [-1]) * (22 * count)
    scores = array("d", [0]) * len(ids)
    buffers = (*postings, offsets, tokens, positives, ids, scores)
    if any(a.itemsize != 4 or len(a) >= 2**32 for a in buffers[:-1]):
        raise OverflowError("rank requires 32-bit indices")
    if score(
        len(postings[0]),
        len(postings[1]) - 1,
        count,
        *(a.buffer_info()[0] for a in buffers),
    ):
        raise MemoryError("BM25 workspace allocation failed")
    results = []
    hits = []
    for doc, value in zip(ids, scores):
        if doc == -1:
            results.append(hits)
            if len(results) == count:
                break
            hits = []
        else:
            hits.append((doc, value))
    return results


def rank(
    passages: list[tuple[str, str]],
    questions: list[str],
    positives: list[int] | None = None,
) -> list[list[tuple[int, float]]]:
    """Return up to 20 (zero-based rowid, positive BM25) hits per question.

    Append an absent requested support with its score (zero for no match).
    Requires Python SQLite with FTS5 and a C++17 compiler; no persistent cache.
    """
    if positives is not None and (
        len(positives) != len(questions)
        or any(not 0 <= p < len(passages) for p in positives)
    ):
        raise ValueError("expected one valid positive passage index per question")
    if not questions or not passages:
        return [[] for _ in questions]
    supports = (
        array("i", positives)
        if positives is not None
        else array("i", [-1]) * len(questions)
    )
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        with closing(sqlite3.connect(tmp / "index.db")) as db:
            queries, normalized = _queries(db, questions)
            ids, postings = _postings(db, passages, set(normalized.values()))
            tokens, offsets = array("I"), array("I", [0])
            fallback = {}
            for i, query in enumerate(queries):
                terms = [normalized.get(w) for w in query]
                if None in terms:
                    fallback[i] = _phrase_search(db, query, supports[i])
                else:
                    tokens.extend(ids[t] for t in terms if t in ids)
                offsets.append(len(tokens))
        del queries, normalized, ids
        results = _score(tmp, postings, offsets, tokens, supports)
        for i, hits in fallback.items():
            results[i] = hits
        return results
