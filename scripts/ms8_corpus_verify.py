"""Read-only cross-split checks and independent reconstruction of a WASI-filtered build."""

import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

from .ms8_corpus import REV, SOURCE, digest, encode, key, norm, shingles, signature
from .ms8_curriculum_large import TOKEN_REV, answer, prompt, split


def disjoint(groups):
    """Reject cross-split copies, including equivalent normalized function names."""
    summary = {}
    for field in ("id", "entry", "instruction", "structure", "solution"):
        a, b = ({norm(x[field]) for x in rows} for rows in groups)
        summary[field] = len(a & b)
        if summary[field]:
            raise ValueError(f"cross-split overlap: {field}")
    return summary


def near(groups):
    """Index *every* dev shingle. At 70% similarity a pair must share 70% of the larger set."""
    train, dev = groups
    index = defaultdict(list)
    sizes = []
    for j, row in enumerate(dev):
        grams = shingles(row["instruction"], 4)
        sizes.append(len(grams))
        for g in grams:
            index[g].append(j)
    best = 0.0
    for row in train:
        grams = shingles(row["instruction"], 4)
        counts = Counter(j for g in grams for j in index.get(g, ()))
        for j, common in counts.items():
            union = len(grams) + sizes[j] - common
            if 10 * common >= 7 * union:
                raise ValueError("cross-split near-duplicate")
            best = max(best, common / union)
    return best


def check(root, workers=2):
    output = root / "verified"
    manifest = json.loads((output / "manifest.json").read_bytes())
    source = root / "candidates.jsonl"
    if (
        manifest["source"],
        manifest["revision"],
        manifest["tokenizer_revision"],
        manifest["verification"],
        manifest["candidate_sha256"],
    ) != (SOURCE, REV, TOKEN_REV, "verified", digest(source.read_bytes())):
        raise ValueError("manifest")
    verdicts = {}
    for i in range(workers):
        for line in (root / f"checks-{i}-of-{workers}.jsonl").read_text().splitlines():
            x = json.loads(line)
            if x["row"] in verdicts:
                raise ValueError("repeated check")
            verdicts[x["row"]] = (i, x["verdict"])
    groups = {"train": [], "dev": []}
    excluded = Counter()
    ids = set()
    structures = set()
    prompts = set()
    with source.open() as f:
        for i, line in enumerate(f):
            worker, status = verdicts.pop(key(line))
            if worker != i % workers:
                raise ValueError("misassigned check")
            if status != "pass":
                excluded[status] += 1
                continue
            row = json.loads(line)
            if split(row) != row["split"] or len(row["checks"]) < 5:
                raise ValueError("split or tests")
            if signature(ast.parse(row["solution"])) != row["structure"]:
                raise ValueError("structure")
            for seen, value in (
                (ids, row["id"]),
                (structures, row["structure"]),
                (prompts, norm(row["instruction"])),
            ):
                if value in seen:
                    raise ValueError("duplicate")
                seen.add(value)
            groups[row["split"]].append(row)
    if verdicts or dict(excluded) != manifest["rejected"]:
        raise ValueError("unaccounted checks")
    for side, rows in groups.items():
        path = output / f"{side}.jsonl"
        summary = {
            "rows": len(rows),
            "domains": dict(Counter(x["domain"] for x in rows)),
            "checks": sum(len(x["checks"]) for x in rows),
            "unique_names": len({norm(x["entry"]) for x in rows}),
            "tokens": [sum(x["tokens"][i] for x in rows) for i in range(2)],
            "sha256": digest(path.read_bytes()),
        }
        if summary != manifest[side] or len(rows) < (10000 if side == "train" else 400):
            raise ValueError("output totals")
        with path.open() as f:
            for row, line in zip(rows, f, strict=True):
                expected = {
                    "id": row["id"],
                    "entry": row["entry"],
                    "user": prompt(row),
                    "assistant": answer(row),
                    "tests": row["checks"],
                    "shard": row["shard"],
                }
                if line != encode(expected):
                    raise ValueError("output content")
    pair = (groups["train"], groups["dev"])
    return {
        "overlap": disjoint(pair),
        "maximum_cross_split_four_word_jaccard": near(pair),
        "manifest": manifest,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    print(json.dumps(check(args.directory, args.workers), indent=2))
