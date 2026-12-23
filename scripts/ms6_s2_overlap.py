"""Persistent conservative S2 lexical overlap checks, not semantic clearance."""

import hashlib
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

from scripts.ms6_s2_curate import grams
from scripts.ms6_s2_prepare import sha

CAP = 32 * 1024**3
NAMES = re.compile(
    r"\b[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}(?:[ \t]+(?:(?:de|del|la|of|the|y|and)[ \t]+)?[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})+\b"
)


def normal(name):
    plain = "".join(
        c
        for c in unicodedata.normalize("NFKD", name.casefold())
        if not unicodedata.combining(c)
    )
    return " ".join(
        t
        for t in re.findall(r"\w+", plain)
        if t not in {"de", "del", "la", "of", "the", "and", "y"}
    )


def keys(text, aliases=()):
    """Accent-fold names; include explicit, cross-language canonical alias-group IDs."""
    names = {normal(name) for name in NAMES.findall(text)}
    names.update(normal(name) for name in aliases)
    return {sha(n.encode()) for n in names if n}


def sig(gram):
    return hashlib.blake2b(gram.encode(), digest_size=12).digest()


class Index:
    """Append-only identification; caller decides when to commit new documents."""

    def __init__(self, path, cap=CAP):
        self.path = Path(path)
        if not 0 < cap <= CAP:
            raise ValueError("index cap")
        self.db = sqlite3.connect(path)
        try:
            self._setup(cap)
        except Exception:
            self.db.close()
            raise

    def _setup(self, cap):
        with closing(self.db.cursor()) as cur:
            size = cur.execute("pragma page_size").fetchone()[0]
            if (
                cap < size
                or cur.execute(f"pragma max_page_count={cap // size}").fetchone()[0]
                * size
                > cap
            ):
                raise ValueError("insufficient index space")
            cur.executescript("""
            CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, digest TEXT UNIQUE NOT NULL, lang TEXT NOT NULL, split TEXT NOT NULL, body TEXT NOT NULL, n INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS terms(term BLOB NOT NULL,id INTEGER NOT NULL,PRIMARY KEY(term,id)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS names(name TEXT NOT NULL,id INTEGER NOT NULL,PRIMARY KEY(name,id)) WITHOUT ROWID;
            """)

    def close(self):
        self.db.close()

    def add(self, doc, aliases=()):
        """Return the first conflict, otherwise insert. Never edit a previous assignment."""
        text = doc["text"]
        lang = doc["lang"]
        split = doc["split"]
        digest = sha(text.encode())
        if digest != doc["sha256"]:
            raise ValueError("document hash mismatch")
        wordset = grams(text)
        if not wordset:
            raise ValueError("no five-grams")
        names = keys(text, aliases)
        # A deterministic common order; hash collisions only increase candidate work.
        prefix = sorted(sig(g) for g in wordset)[: len(wordset) // 5 + 1]
        with self.db:
            if self.db.execute(
                "SELECT 1 FROM docs WHERE digest=?", (digest,)
            ).fetchone():
                return "exact"
            for key in sorted(names):
                if self.db.execute(
                    "SELECT 1 FROM names JOIN docs USING(id) WHERE name=? AND (lang<>? OR split<>?) LIMIT 1",
                    (key, lang, split),
                ).fetchone():
                    return "reserved-name"
            ids = set()
            for start in range(0, len(prefix), 400):
                part = prefix[start : start + 400]
                sql = (
                    "SELECT DISTINCT id FROM terms WHERE term IN ("
                    + ",".join("?" for _ in part)
                    + ")"
                )
                ids.update(row[0] for row in self.db.execute(sql, part))
            for i in sorted(ids):
                row = self.db.execute(
                    "SELECT body FROM docs WHERE id=? AND n*5>=? AND n*4<=?",
                    (i, 4 * len(wordset), 5 * len(wordset)),
                ).fetchone()
                if row:
                    other = grams(row[0])
                    intersection = len(wordset & other)
                    if 9 * intersection >= 4 * (len(wordset) + len(other)):
                        return "near"
            i = self.db.execute(
                "INSERT INTO docs(digest,lang,split,body,n) VALUES(?,?,?,?,?)",
                (digest, lang, split, text, len(wordset)),
            ).lastrowid
            self.db.executemany(
                "INSERT INTO terms VALUES(?,?)", ((k, i) for k in sorted(set(prefix)))
            )
            self.db.executemany(
                "INSERT INTO names VALUES(?,?)", ((k, i) for k in sorted(names))
            )
        return None
