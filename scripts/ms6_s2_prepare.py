# /// script
# requires-python = ">=3.11"
# dependencies = ["zstandard==0.26.0", "tldextract==5.4.0"]
# ///
"""Private S2 HPLT 3 prefix preparation. Never publish cache, passages or row metadata."""

import argparse
import hashlib
import itertools
import json
import os
import re
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import tldextract
import zstandard

MAP = {
    "eng": "0cc93612a76051e43a904349442e8c0820f47bc4671dc34f5cd638a9ee1cef24",
    "spa": "71f5712b88233d940ba25df782073a2b6dca2705964cdd44fdfe8392e779d59a",
}
START = {
    "train": 0,
    "valid": 600,
    "coverage": 650,
    "probe_fit": 710,
    "probe_assess": 740,
    "anchor": 770,
    "core": 800,
    "S2A": 830,
    "S2B": 850,
    "S3": 870,
    "S4": 890,
    "S4A": 910,
    "S5": 930,
}
EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)
EXCLUDE = re.compile(
    r"wikimedia|wikipedia|wikidata|wikisource|dbpedia|wikiwand|project gutenberg|"
    r"benchmark dataset|huggingface\.co|github\.com|creative commons attribution.sharealike|"
    r"translated (?:from|by)|traducci[oó]n (?:del|de|por)|traducid[ao] (?:del|por)|"
    r"google translate|machine translation|\b(?:squad|xnli|mlqa|xquad|h[eé]llaswag)\b|"
    r"\bchapter [ivx\d]+\b|\bcap[ií]tulo [ivx\d]+\b|https?://|\S+@\S+|\d{9,}",
    re.IGNORECASE,
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def partition(domain):
    bucket = int(sha(f"S2-v1|reserve|{domain}".encode()), 16) % 1000
    return max((v, k) for k, v in START.items() if v <= bucket)[1]


def first_shard(root, lang, score):
    raw = (root / f"{lang}.map").read_bytes()
    if sha(raw) != MAP[lang]:
        raise ValueError("source map changed")
    rows = [u for u in raw.decode().splitlines() if f"/{score}_" in u]
    return min(rows, key=lambda u: sha(f"S2-v1|{lang}_Latn|{u}".encode()))


def cache_file(root, url):
    return root / "".join(url.split("/")[-2:])


def extend(path, url, size):
    """Append ordered, validated ranges only. Never fall back to a whole file."""
    start = path.stat().st_size if path.exists() else 0
    while start < size:
        end = min(start + 8 * 1024**2, size)
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-{end - 1}"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.status != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-{end - 1}/"):
                raise ValueError("wrong byte range")
            block = response.read(end - start)
            if len(block) != end - start:
                raise ValueError("incomplete shard range")
            with path.open("ab") as out:
                out.write(block)
        start = end


def records(root, lang, score, receipt):
    url = first_shard(root, lang, score)
    path = cache_file(root, url)
    digest = hashlib.sha256()
    decoder = zstandard.ZstdDecompressor().decompressobj()
    pending = b""
    ordinal = 0
    with path.open("rb") as f:
        while block := f.read(65536):
            digest.update(block)
            lines = (pending + decoder.decompress(block)).split(b"\n")
            pending = lines.pop()
            for line in lines:
                ordinal += 1
                receipt[url] = {
                    "bytes": f.tell(),
                    "sha256": digest.hexdigest(),
                    "rows": ordinal,
                }
                yield json.loads(line), url, ordinal
    raise ValueError(f"extend prefix: {path.name}, {ordinal} complete rows")


def band_rows(root, lang, lo, receipt):
    streams = [records(root, lang, i, receipt) for i in (lo, lo + 1)]
    for index in itertools.cycle(range(2)):
        for row, url, n in itertools.islice(streams[index], 1024):
            yield row, url, n, lo + index


def eligible(d, lang):
    if (
        d.get("filter") != "keep"
        or d.get("pii") != []
        or not all(
            d.get(k) for k in ("id", "ts", "u", "text", "lang", "prob", "web-register")
        )
    ):
        return "metadata"
    if d["lang"][0] != lang + "_Latn" or not 0.90 <= d["prob"][0] <= 1:
        return "language"
    try:
        source = urlsplit(d["u"])
        domain = EXTRACT(
            (source.hostname or "").encode("idna").decode()
        ).top_domain_under_public_suffix
    except (ValueError, UnicodeError):
        return "domain"
    if not domain or source.scheme not in ("https", "http"):
        return "domain"
    split = partition(domain)
    if split not in ("train", "valid", "coverage"):
        return "reserved"
    text = unicodedata.normalize(
        "NFC", d["text"].replace("\r\n", "\n").replace("\r", "\n")
    ).strip()
    raw = text.encode()
    if (
        not 1200 <= len(raw) <= 24000
        or "\ufffd" in text
        or EXCLUDE.search(text)
        or EXCLUDE.search(domain + source.path)
    ):
        return "scope"
    scores = d["web-register"]
    if max(scores.get(k, 0) for k in ("MT", "fi", "IP", "LY", "ID", "SP")) >= 0.45:
        return "register"
    if max(scores.get(k, 0) for k in ("IN", "ne", "HI")) < 0.55:
        return "prose"
    words = re.findall(r"[^\W\d_]+", text.lower())
    if (
        len(words) < 180
        or len(set(words)) < 0.23 * len(words)
        or sum(map(len, words)) < 0.65 * len(text)
        or len(re.findall(r"[.!?](?:\s|$)", text)) < 6
    ):
        return "quality"
    if re.search(r"(<[^>]+>.*){2}|\x00|(?:\S{65})|(?:[|{}<>].*){4}", text):
        return "markup"
    return {
        "text": text,
        "domain": domain,
        "split": split,
        "date": d["ts"],
        "id": d["id"],
        "confidence": d["prob"][0],
        "sha256": sha(raw),
        "score_register": max(("IN", "ne", "HI"), key=lambda k: scores.get(k, 0)),
    }


def candidates(root, lang, lo, receipt, reject):
    for row, url, n, score in band_rows(root, lang, lo, receipt):
        item = eligible(row, lang)
        if isinstance(item, str):
            reject[item] += 1
            continue
        yield {**item, "url": url, "row": n, "score": score, "lang": lang}


def review(root, output):
    selected = []
    seen = set()
    receipt = {}
    rejects = Counter()
    for lang in MAP:
        for lo, target in ((5, 40), (7, 100), (9, 60)):
            count = 0
            for item in candidates(root, lang, lo, receipt, rejects):
                if (
                    item["split"] != "coverage"
                    or item["domain"] in seen
                    or item["sha256"] in seen
                ):
                    continue
                seen.update((item["sha256"], item["domain"]))
                selected.append(item)
                count += 1
                if count == target:
                    break
    output.mkdir(exist_ok=False)
    for lang in MAP:
        docs = [d for d in selected if d["lang"] == lang]
        with (output / f"{lang}.jsonl").open("x") as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({"number": i, **d}, ensure_ascii=False) + "\n")
    (output / "sources.json").write_text(
        json.dumps({"prefixes": receipt, "rejects": rejects}, indent=2)
    )


def assess(rows, ratings, lang):
    """Validate completeness before applying the frozen, conjunctive thresholds."""
    if (
        len(rows) != 200
        or len(ratings) != 200
        or {r["number"] for r in ratings} != set(range(200))
    ):
        raise ValueError("missing or repeated decision")
    if [d["number"] for d in rows] != list(range(200)) or any(
        d["lang"] != lang
        or partition(d["domain"]) != "coverage"
        or sha(d["text"].encode()) != d["sha256"]
        for d in rows
    ):
        raise ValueError("changed document or partition")
    for field in ("sha256", "domain"):
        if len({r[field] for r in rows}) != 200:
            raise ValueError("duplicate review document or domain")
    if Counter((d["score"] - 5) // 2 for d in rows) != {0: 40, 1: 100, 2: 60}:
        raise ValueError("unexpected band allocation")
    fields = ("usable", "news", "explanation", "public")
    for r in ratings:
        if any(type(r[k]) is not bool for k in fields) or not str(r["reason"]).strip():
            raise ValueError("incomplete classification")
        if lang == "spa" and r["region"] not in ("Spain", "Latin America", "unknown"):
            raise ValueError("unknown region label")
    counts = {k: sum(r["usable"] and r[k] for r in ratings) for k in fields}
    return {
        "n": len(rows),
        "counts": counts,
        "passed": counts["usable"] >= 190 and all(counts[k] >= 20 for k in fields[1:]),
        "regions": dict(Counter(r["region"] for r in ratings)) if lang == "spa" else {},
    }


def check_coverage(folder):
    results = {}
    domains = set()
    hashes = set()
    for lang in MAP:
        data = (folder / f"{lang}.jsonl").read_bytes()
        labels = (folder / f"{lang}-ratings.json").read_bytes()
        rows = list(map(json.loads, data.splitlines()))
        result = assess(rows, json.loads(labels), lang)
        for row in rows:
            if row["domain"] in domains or row["sha256"] in hashes:
                raise ValueError("overlapping review sources")
            domains.add(row["domain"])
            hashes.add(row["sha256"])
        results[lang] = {
            **result,
            "selection_sha256": sha(data),
            "ratings_sha256": sha(labels),
        }
    return {"languages": results, "passed": all(v["passed"] for v in results.values())}


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--review", type=Path)
    mode.add_argument("--assess", type=Path)
    mode.add_argument("--fetch", nargs=3, metavar=("LANG", "SCORE", "MIB"))
    args = p.parse_args()
    if args.fetch:
        lang, score, mib = args.fetch
        if not 5 <= int(score) <= 10 or not 1 <= int(mib) <= 256:
            p.error("bad prefix")
        url = first_shard(args.root, lang, int(score))
        extend(cache_file(args.root, url), url, int(mib) * 1024**2)
    elif args.review:
        review(args.root, args.review)
    else:
        result = check_coverage(args.assess)
        print(json.dumps(result, indent=2, sort_keys=True))
        raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
