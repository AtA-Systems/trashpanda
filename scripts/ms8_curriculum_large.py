"""Build and verify disjoint coding data. Only WASI executes untrusted Python."""

import argparse
import collections
import json
import os
import re
import textwrap
from pathlib import Path
from urllib.request import urlopen

from . import ms8_wasi
from .ms8_corpus import REV, SOURCE, digest, encode, key, norm, shingles

TOKEN_REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
TOKEN_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def tokenizer(root):
    from tokenizers import Tokenizer

    path = root / "tokenizer.json"
    if not path.exists():
        with urlopen(
            f"https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/{TOKEN_REV}/tokenizer.json",
            timeout=60,
        ) as f:
            data = f.read()
        if digest(data) != TOKEN_SHA:
            raise ValueError("tokenizer digest")
        path.write_bytes(data)
    if digest(path.read_bytes()) != TOKEN_SHA:
        raise ValueError("tokenizer digest")
    return Tokenizer.from_file(str(path))


def prompt(row):
    return f"{row['instruction']}\n\nUse the function name `{row['entry']}`. Return the complete solution in a single Python code block."


def answer(row):
    return "```python\n" + row["solution"] + "\n```"


def tests(row):
    return (
        "def check(candidate):\n"
        + textwrap.indent("\n".join(row["checks"]), "    ")
        + "\n"
    )


def split(row):
    return (
        "dev" if int(key("group:" + norm(row["entry"]))[:8], 16) % 20 == 0 else "train"
    )


def select(root):
    tok = tokenizer(root)
    counts = collections.Counter()
    seen = set()
    index = collections.defaultdict(list)
    grams = []
    with (
        (root / "candidates.jsonl").open("x") as f,
        (root / "pool.jsonl").open() as src,
    ):
        for line in src:
            row = json.loads(line)
            q = row["instruction"]
            if re.search(
                r"\b(?:exploit|malware|keylogger|ransomware|shellcode|phishing|backdoor|brute.force|password.crack|decrypt|vulnerability|exploitability|injection|payload|cyberattack|botnet|hacking|spyware|exfiltrate)\b",
                q,
                re.IGNORECASE,
            ):
                continue
            if re.search(
                r"\b(?:java|javascript|typescript|rust|ruby|golang|php|kotlin|pseudocode)\b|C\+\+",
                q,
            ):
                continue
            lengths = [
                len(tok.encode(v, add_special_tokens=False).ids)
                for v in (prompt(row), answer(row))
            ]
            if sum(lengths) > 960 or not 30 <= lengths[1] <= 512:
                continue
            # Exact high-similarity check on sets of four-word shingles via a prefix index.
            g = sorted({int(key(x)[:16], 16) for x in shingles(q, 4)})
            if not g or row["structure"] in seen:
                continue
            prefix = g[: len(g) * 3 // 10 + 1]
            candidates = {j for h in prefix for j in index[h]}
            gs = set(g)
            if any(
                10 * len(gs & grams[j]) >= 7 * len(gs | grams[j]) for j in candidates
            ):
                continue
            for h in prefix:
                index[h].append(len(grams))
            grams.append(gs)
            seen.add(row["structure"])
            row["split"] = split(row)
            row["tokens"] = lengths
            counts[row["split"]] += 1
            f.write(encode(row))
    print(dict(counts), flush=True)


def audit(root, assets, worker, workers):
    path = root / f"checks-{worker}-of-{workers}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            result = json.loads(line)
            done[result["row"]] = result["verdict"]
    with path.open("a") as f, (root / "candidates.jsonl").open() as src:
        n = 0
        for i, line in enumerate(src):
            if i % workers != worker or key(line) in done:
                continue
            row = json.loads(line)
            status = ms8_wasi.grade(row["solution"], tests(row), row["entry"], assets)
            f.write(encode({"row": key(line), "verdict": status}))
            f.flush()
            n += 1
            if n % 250 == 0:
                print(worker, n, flush=True)


def publish(root, workers, verified):
    results = {}
    if verified:
        for i in range(workers):
            for line in (
                (root / f"checks-{i}-of-{workers}.jsonl").read_text().splitlines()
            ):
                result = json.loads(line)
                if result["row"] in results:
                    raise ValueError("duplicate result")
                results[result["row"]] = result["verdict"]
    name = "verified" if verified else "upstream-tested"
    out = root / name
    if out.exists():
        raise ValueError("destination exists")
    stats = {
        "source": SOURCE,
        "revision": REV,
        "attribution": "NVIDIA OpenCodeInstruct, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ ; filtered, reformatted, grouped, deduplicated; original IDs retained.",
        "verification": name,
        "tokenizer_revision": TOKEN_REV,
        "candidate_sha256": digest((root / "candidates.jsonl").read_bytes()),
    }
    splits = {"train": [], "dev": []}
    rejected = collections.Counter()
    seen = set()
    with (root / "candidates.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in seen or split(row) != row["split"]:
                raise ValueError("split or ID")
            seen.add(row["id"])
            if verified:
                status = results.pop(key(line))
                if status != "pass":
                    rejected[status] += 1
                    continue
            splits[row["split"]].append(row)
    if results or len(splits["train"]) < 10000 or len(splits["dev"]) < 400:
        raise ValueError("incomplete or undersized corpus")
    stats["rejected"] = dict(rejected)
    out.mkdir()
    for side, rows in splits.items():
        path = out / f"{side}.jsonl"
        with path.open("x") as f:
            for x in rows:
                f.write(
                    encode(
                        {
                            "id": x["id"],
                            "user": prompt(x),
                            "assistant": answer(x),
                            "entry": x["entry"],
                            "tests": x["checks"],
                            "shard": x["shard"],
                        }
                    )
                )
        stats[side] = {
            "rows": len(rows),
            "unique_names": len({norm(x["entry"]) for x in rows}),
            "tokens": [sum(z) for z in zip(*(x["tokens"] for x in rows), strict=True)],
            "checks": sum(len(x["checks"]) for x in rows),
            "domains": dict(collections.Counter(x["domain"] for x in rows)),
            "sha256": digest(path.read_bytes()),
        }
    (out / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=["select", "preview", "audit", "publish"])
    parser.add_argument("--assets", type=Path, default=Path("runs/ms8-wasi"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("worker range")
    if args.action == "select":
        select(args.directory)
    elif args.action == "audit":
        audit(args.directory, args.assets, args.worker, args.workers)
    else:
        publish(args.directory, args.workers, args.action == "publish")
