"""Verify the private candidate index against source receipts. No code execution."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .ms8_repo_families import CAP, SPLITS, partition
from .ms8_repository_pool import LICENSES, VERSION, digest, sources

TEST_PATH = re.compile(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]+_test\.py$)", re.IGNORECASE)
FIX_WORD = re.compile(
    r"\b(fix(?:e[sd]|ing)?|bugs?|regressions?|bugfix)\b", re.IGNORECASE
)


def audit(folder, inventory):
    expected = {s["name"] + ".jsonl.zst": s for s in inventory}
    if not expected or set(expected) != {p.name for p in folder.glob("*.jsonl.zst")}:
        raise ValueError("source inventory mismatch")
    locations = defaultdict(dict)
    sizes = Counter()
    commits = set()
    counts = {k: Counter() for k in SPLITS}
    index = folder / "families.tsv"
    with index.open(encoding="utf8") as f:
        for x in csv.DictReader(f, delimiter="\t"):
            shard = x["shard"]
            n = int(x["line"])
            key = x["family"]
            commit = x["commit"]
            if (
                shard not in expected
                or n < 1
                or n in locations[shard]
                or commit in commits
                or not re.fullmatch("[a-f0-9]{32}", key)
                or partition(bytes.fromhex(key)) != x["split"]
            ):
                raise ValueError("invalid or duplicate candidate")
            sizes[key] += 1
            if sizes[key] > CAP:
                raise ValueError("family cap exceeded")
            locations[shard][n] = (commit, key, x["split"])
            commits.add(commit)
    del commits
    bases = {}
    edits = set()
    licenses = Counter()
    raw = kept = 0
    for name, spec in expected.items():
        path = folder / name
        info = json.loads((folder / (spec["name"] + ".json")).read_bytes())
        if (
            info["source"] != spec
            or info["version"] != VERSION
            or info["compressed_sha256"] != digest(path)
            or info["rows"] != sum(info["counts"].values())
        ):
            raise ValueError("receipt mismatch")
        raw += info["rows"]
        lines = 0
        with subprocess.Popen(
            ["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE
        ) as reader:
            for lines, line in enumerate(reader.stdout, 1):
                ref = locations[name].pop(lines, None)
                if ref is None:
                    continue
                commit, key, split = ref
                x = json.loads(line)
                if x["commit"] != commit or x["license"] not in LICENSES:
                    raise ValueError("indexed source mismatch")
                for alias in x["repos"]:
                    base = alias.casefold().split("/")[1]
                    if bases.setdefault(base, key) != key:
                        raise ValueError("shared repository across families")
                pair = tuple(
                    hashlib.sha256(" ".join(x[k].split()).encode()).digest()
                    for k in ("old_contents", "new_contents")
                )
                if pair in edits:
                    raise ValueError("duplicate edit")
                edits.add(pair)
                licenses[x["license"]] += 1
                c = counts[split]
                c["edits"] += 1
                c["test_path"] += bool(TEST_PATH.search(x["new_file"]))
                c["fix_subject"] += bool(FIX_WORD.search(x["subject"]))
                c["before_bytes"] += len(x["old_contents"].encode())
                c["after_bytes"] += len(x["new_contents"].encode())
                c["whitespace_folded_equal"] += pair[0] == pair[1]
        if (
            reader.returncode
            or locations[name]
            or lines != info["counts"].get("kept", 0)
        ):
            raise ValueError("source row count mismatch")
        kept += lines
    summary = json.loads((folder / "families.json").read_bytes())
    for s in SPLITS:
        if counts[s]["edits"] != summary["splits"][s]["after_cap"]:
            raise ValueError("partition count mismatch")
    if (
        len(edits) != summary["after_cap"]
        or kept != summary["input_rows"]
        or len(sizes) != summary["groups"]
    ):
        raise ValueError("summary mismatch")
    return {
        "raw_rows": raw,
        "candidate_rows": kept,
        "indexed_edits": len(edits),
        "families": len(sizes),
        "licenses": licenses,
        "counts": counts,
        "index_sha256": digest(index),
        "verified_exercises": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--shards", required=True, type=int, choices=range(459), metavar="0..458"
    )
    args = parser.parse_args()
    print(
        json.dumps(audit(args.folder, sources(args.shards)), indent=2, sort_keys=True)
    )
