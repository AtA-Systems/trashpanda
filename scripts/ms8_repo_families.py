"""Build candidate repository splits, not a final decontaminated dataset.

Co-listed aliases connect all their basenames; equal basenames subsume equal
aliases. This deliberately over-merges unrelated namesakes. Either file side
can link to either side via whole-source equality after whitespace folding
(which can also conflate indentation or literals). Short/common sources,
modified copies and renamed forks without a surviving link can escape grouping.
Only the supplied aliases (at most 32 per record) are known. Digest collisions
are assumed negligible. Family IDs are snapshot-relative, not persistent IDs.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
from array import array
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

CAP = 32
MAX_BASES = 10
MIN_SOURCE = 512
SPLITS = ("train", "dev", "holdout")


def digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


class Candidate(NamedTuple):
    priority: bytes
    commit: bytes
    pair: bytes
    key: bytes
    shard: str
    line: int


class Families:
    def __init__(self):
        # Negative sizes at roots; other entries are parent indices.
        self.parents = array("i")
        self.keys = []

    def add(self, key):
        self.keys.append(key)
        self.parents.append(-1)
        return len(self.parents) - 1

    def root(self, i):
        p = self.parents
        while p[i] >= 0:
            if p[p[i]] >= 0:
                p[i] = p[p[i]]
            i = p[i]
        return i

    def union(self, i, j):
        a, b = self.root(i), self.root(j)
        if a == b:
            return
        p = self.parents
        if p[a] > p[b]:
            a, b = b, a
        p[a] += p[b]
        p[b] = a
        self.keys[a] = min(self.keys[a], self.keys[b])


def basenames(repos, db):
    if not isinstance(repos, list) or not 1 <= len(repos) <= 32:
        raise ValueError("expected 1–32 repository aliases")
    bases = set()
    for repo in repos:
        alias = repo.strip().casefold()
        if not re.fullmatch(r"[^/\s]+/[^/\s]+", alias):
            raise ValueError("invalid owner/name")
        db.execute(
            "INSERT OR IGNORE INTO aliases VALUES (?)", (digest(alias.encode()),)
        )
        bases.add(digest(alias.split("/")[1].encode()))
    return sorted(bases)


def source(text, bases, index, links):
    normalized = " ".join(text.split())
    key = digest(normalized.encode())
    if len(normalized) - normalized.count(" ") >= MIN_SOURCE:
        # Delay all source unions until EOF: even a late 11th basename
        # invalidates every earlier link. One representative per name suffices.
        names = links.setdefault(key, {})
        if names is not None:
            for base in bases:
                names.setdefault(base, index)
                if len(names) > MAX_BASES:
                    links[key] = None
                    break
    return key


def ingest(folder, db, families, rows):
    # Up to 16M different aliases AND basenames: keep these indexes on disk.
    db.executescript("""
        PRAGMA cache_size = -65536;
        CREATE TABLE aliases (id BLOB PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE bases (id BLOB PRIMARY KEY, first_row INTEGER) WITHOUT ROWID;
    """)
    links = {}
    shards = sorted(folder.glob("*.jsonl.zst"))
    if not shards:
        raise ValueError("no .jsonl.zst shards")
    for shard in shards:
        if any(c in shard.name for c in "\t\r\n"):
            raise ValueError("invalid TSV shard name")
        cmd = ["zstd", "-dc", "--", str(shard)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            for line, raw in enumerate(proc.stdout, 1):
                try:
                    record = json.loads(raw)
                    if not re.fullmatch("[0-9a-fA-F]{40}", record["commit"]):
                        raise ValueError("invalid commit")
                    commit = bytes.fromhex(record["commit"])
                    bases = basenames(record["repos"], db)
                    i = families.add(bases[0])
                    for base in bases:
                        insert = db.execute(
                            "INSERT OR IGNORE INTO bases VALUES (?, ?)", (base, i)
                        )
                        if not insert.rowcount:
                            (first,) = db.execute(
                                "SELECT first_row FROM bases WHERE id=?", (base,)
                            ).fetchone()
                            families.union(i, first)
                    old = source(record["old_contents"], bases, i, links)
                    new = source(record["new_contents"], bases, i, links)
                    pair = digest(old + new)
                    rows.append(
                        Candidate(
                            digest(commit + pair),
                            commit,
                            pair,
                            bases[0],
                            shard.name,
                            line,
                        )
                    )
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise ValueError(
                        f"invalid candidate at {shard.name}:{line}"
                    ) from None
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)

    common = 0
    for names in links.values():
        if names is None:
            common += 1
        elif len(names) > 1:
            indices = iter(names.values())
            first = next(indices)
            for i in indices:
                families.union(first, i)
    return {
        "shards": len(shards),
        "distinct_aliases": db.execute("SELECT count(*) FROM aliases").fetchone()[0],
        "distinct_basenames": db.execute("SELECT count(*) FROM bases").fetchone()[0],
        "common_hashes_skipped": common,
    }


def partition(key):
    # Rehash rather than splitting on the biased minimum basename digest.
    bucket = int.from_bytes(digest(b"split:" + key), "big") % 100
    return "train" if bucket < 90 else "dev" if bucket < 95 else "holdout"


def emit(path, families, rows):
    commits, pairs = set(), set()
    counts = array("I", [0]) * len(rows)
    splits = {name: {"groups": 0, "before_cap": 0, "after_cap": 0} for name in SPLITS}
    duplicates = {"commit": 0, "pair": 0}
    with path.open("w", encoding="utf-8", newline="") as out:
        out.write("commit\tfamily\tsplit\tshard\tline\n")
        for i in sorted(range(len(rows)), key=rows.__getitem__):
            row = rows[i]
            if row.commit in commits:
                duplicates["commit"] += 1
                continue
            if row.pair in pairs:
                duplicates["pair"] += 1
                continue
            commits.add(row.commit)
            pairs.add(row.pair)
            root = families.root(i)
            key = families.keys[root]
            split = partition(key)
            stats = splits[split]
            stats["before_cap"] += 1
            counts[root] += 1
            if counts[root] > CAP:
                continue
            if counts[root] == 1:
                stats["groups"] += 1
            stats["after_cap"] += 1
            out.write(
                f"{row.commit.hex()}\t{key.hex()}\t{split}\t{row.shard}\t{row.line}\n"
            )
    return {
        "candidate_only": True,
        "decontaminated": False,
        "input_rows": len(rows),
        "duplicates_removed": duplicates,
        "groups_before_dedup": sum(p < 0 for p in families.parents),
        "groups": sum(s["groups"] for s in splits.values()),
        "cap": CAP,
        "before_cap": len(commits),
        "after_cap": sum(s["after_cap"] for s in splits.values()),
        "splits": splits,
    }


def build(folder: Path):
    families = Families()
    rows = []
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        with closing(sqlite3.connect(work / "index.db")) as db:
            summary = ingest(folder, db, families, rows)
        tsv = work / "families.tsv"
        report = work / "families.json"
        summary.update(emit(tsv, families, rows))
        report.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tsv.replace(folder / tsv.name)
        report.replace(folder / report.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
