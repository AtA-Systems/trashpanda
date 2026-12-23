"""S2 private candidate datasets. No training, external requests or evaluation promotion."""

import argparse
import hashlib
import heapq
import json
import os
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import orjson
import zstandard

from scripts import ms6_s2_prepare as s
from scripts.ms6_s2_curate import RISKS, clean, encode
from scripts.ms6_s2_overlap import Index
from scripts.ms6_s2_pack import UPDATE, pack, verify


def extract(cache, output, lang, score):
    url = s.first_shard(cache, lang, score)
    path = s.cache_file(cache, url)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = f"{lang}-{score}"
    final = output / (name + ".jsonl")
    receipt = output / (name + ".json")
    if receipt.exists():
        meta = json.loads(receipt.read_bytes())
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if (
            meta["sha256"] != digest
            or meta["url"] != url
            or meta["bytes"] != path.stat().st_size
            or s.sha(final.read_bytes()) != meta["output_sha256"]
        ):
            raise ValueError("changed extraction")
        return meta
    temp = final.with_suffix(".partial")
    count = Counter()
    sizes = Counter()
    h = hashlib.sha256()
    out_hash = hashlib.sha256()
    decoder = zstandard.ZstdDecompressor().decompressobj()
    pending = b""
    n = 0
    with path.open("rb") as src, temp.open("wb") as dest:
        while block := src.read(65536):
            h.update(block)
            lines = (pending + decoder.decompress(block)).split(b"\n")
            pending = lines.pop()
            for line in lines:
                n += 1
                d = orjson.loads(line)
                if not d.get("text") or len(d["text"]) < 300 or len(d["text"]) > 30000:
                    count["length"] += 1
                    continue
                scores = d.get("web-register") or {}
                if (
                    max(scores.get(k, 0) for k in ("MT", "fi", "IP", "LY", "ID", "SP"))
                    >= 0.45
                    or max(scores.get(k, 0) for k in ("IN", "ne", "HI")) < 0.55
                ):
                    count["register"] += 1
                    continue
                item = s.eligible(d, lang)
                if isinstance(item, str):
                    count[item] += 1
                    continue
                if item["split"] not in ("train", "valid"):
                    count["reserved"] += 1
                    continue
                text = item["text"]
                if RISKS.search(text):
                    count["risk"] += 1
                    continue
                chunks = [t.strip() for t in text.splitlines() if t.strip()]
                if (
                    not chunks
                    or sum(len(t) for t in chunks if len(t) >= 85) < 0.68 * len(text)
                    or len(set(chunks)) < 0.86 * len(chunks)
                ):
                    count["nonprose"] += 1
                    continue
                strict = clean(text)
                row = {
                    **item,
                    "url": url,
                    "row": n,
                    "score": score,
                    "lang": lang,
                    "strict": strict,
                }
                raw = encode(row)
                dest.write(raw)
                out_hash.update(raw)
                split = item["split"]
                count[split] += 1
                sizes[split] += len(text.encode())
                if strict:
                    sizes[split + "_strict"] += len(text.encode())
        dest.flush()
        os.fsync(dest.fileno())
    result = {
        "lang": lang,
        "score": score,
        "url": url,
        "bytes": path.stat().st_size,
        "sha256": h.hexdigest(),
        "output_sha256": out_hash.hexdigest(),
        "rows": n,
        "counts": dict(count),
        "sizes": dict(sizes),
    }
    os.replace(temp, final)
    with receipt.open("xb") as f:
        f.write(encode(result))
    return result


def rank(row):
    block, offset = divmod(row["row"] - 1, 1024)
    return block, 1 - row["score"] % 2, offset


def ordered(pool, lang, lo, split, strict):
    def records(score):
        path = pool / f"{lang}-{score}.jsonl"
        info = json.loads(path.with_suffix(".json").read_bytes())
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["output_sha256"]:
                raise ValueError("altered pool")
            f.seek(0)
            last = 0
            for line in f:
                doc = orjson.loads(line)
                if (
                    not last < doc["row"] <= info["rows"]
                    or doc["url"] != info["url"]
                    or doc["score"] != score
                    or doc["lang"] != lang
                ):
                    raise ValueError("invalid source order")
                last = doc["row"]
                if doc["split"] == split and (not strict or doc["strict"]):
                    yield doc

    yield from heapq.merge(records(lo), records(lo + 1), key=rank)


def build(pool, folder, panels, *, tier=610, strict=True, selected=None):
    """Build private candidates, never promote an audit pass or authorize training."""
    if tier not in (610, 6100) or len(panels) != 2:
        raise ValueError("expected two excluded panels and a supported tier")
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=folder.parent) as tmp,
        closing(Index(Path(tmp) / "seen.sqlite")) as idx,
    ):
        idx.db.execute("PRAGMA journal_mode=MEMORY")
        idx.db.execute("PRAGMA synchronous=OFF")
        idx.db.execute("PRAGMA cache_size=-160000")
        excluded = set()
        reserved = set()
        counts = Counter()
        inventory = {}
        for panel in panels:
            for lang in s.MAP:
                rows = (panel / f"{lang}.jsonl").read_bytes().splitlines()
                if len(rows) != 200:
                    raise ValueError("incomplete exclusion panel")
                for line in rows:
                    d = orjson.loads(line)
                    if (
                        s.partition(d["domain"]) != "coverage"
                        or s.sha(d["text"].encode()) != d["sha256"]
                    ):
                        raise ValueError("invalid panel")
                    excluded.add(d["domain"])
                    reserved.add(d["sha256"])
                    idx.add({**d, "lang": "reserved", "split": "coverage"})

        def unique(lang, band, split):
            for d in ordered(pool, lang, band, split, strict):
                if selected is not None and d["sha256"] not in selected:
                    continue
                if d["domain"] in excluded or d["sha256"] in reserved:
                    counts["excluded"] += 1
                    continue
                conflict = idx.add(d)
                if conflict:
                    counts[conflict] += 1
                    continue
                yield d

        dest = Path(tmp) / "files"
        dest.mkdir(mode=0o700)
        for split in ("valid", "train"):
            for lang in s.MAP:
                streams = {b: unique(lang, b, split) for b in (5, 7, 9)}
                m = pack(dest, lang, split, streams)
                if m != verify(dest, lang, split):
                    raise ValueError("verification mismatch")
                inventory[lang + "-" + split] = {
                    "bytes": m["bytes"],
                    "sha256": m["bin_sha256"],
                    "domains": len(m["domains"]),
                    "documents": sum(d["used"] > 0 for d in m["documents"]),
                    "max_share": max(d["share"] for d in m["domains"].values()),
                }
        if tier == 6100:
            for lang in s.MAP:
                prefix = verify(dest, lang, "train")
                bands = {b: [] for b in (5, 7, 9)}
                lookup = {d["sha256"]: d for d in prefix["documents"]}

                def expand(band, language=lang, seen=lookup, initial=bands):
                    last = 0
                    for doc in ordered(pool, language, band, "train", strict):
                        if (
                            doc["sha256"] in seen
                            and doc["row"] == seen[doc["sha256"]]["row"]
                            and doc["url"] == seen[doc["sha256"]]["url"]
                        ):
                            yield doc
                            last += 1
                        elif last == len(initial[band]) and (
                            selected is None or doc["sha256"] in selected
                        ):
                            if doc["domain"] in excluded or doc["sha256"] in reserved:
                                continue
                            reason = idx.add(doc)
                            if reason:
                                counts[reason] += 1
                                continue
                            yield doc

                for d in prefix["documents"]:
                    bands[d["band"]].append(d)
                full = dest / "100M"
                m = pack(
                    full, lang, "train", {b: expand(b) for b in bands}, updates=6100
                )
                if (
                    m != verify(full, lang, "train")
                    or s.sha(
                        (full / ("en" if lang == "eng" else "es"))
                        .with_suffix(".train.bin")
                        .read_bytes()[: 610 * UPDATE]
                    )
                    != prefix["bin_sha256"]
                ):
                    raise ValueError("changed 10M prefix")
                inventory[lang + "-100M"] = {
                    "bytes": m["bytes"],
                    "sha256": m["bin_sha256"],
                    "domains": len(m["domains"]),
                    "documents": sum(d["used"] > 0 for d in m["documents"]),
                    "max_share": max(d["share"] for d in m["domains"].values()),
                }
        summary = {
            "streams": inventory,
            "review": "automatic only" if selected is None else "model selected",
            "training_authorized": False,
            "strict": strict,
            "conflicts": dict(counts),
            "sources": [
                json.loads(p.read_bytes()) for p in sorted(pool.glob("*.json"))
            ],
        }
        (dest / "summary.json").write_bytes(encode(summary))
        os.rename(dest, folder)
        return inventory


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    scan = modes.add_parser("extract")
    scan.add_argument("cache", type=Path)
    scan.add_argument("output", type=Path)
    scan.add_argument("lang", choices=s.MAP)
    scan.add_argument("score", type=int, choices=range(5, 11))
    make = modes.add_parser("pack")
    make.add_argument("pool", type=Path)
    make.add_argument("folder", type=Path)
    make.add_argument("panels", nargs=2, type=Path)
    make.add_argument("--tier", type=int, choices=(610, 6100), default=610)
    make.add_argument(
        "--selected",
        type=Path,
        help="Private JSON array of model-selected SHA-256 digests; restricts selection to this list instead of strict typography",
    )
    a = p.parse_args()
    if a.mode == "extract":
        r = extract(a.cache, a.output, a.lang, a.score)
        print(r["lang"], r["score"], r["rows"], r["sizes"], flush=True)
    else:
        approved = None
        if a.selected is not None:
            approved = set(json.loads(a.selected.read_bytes()))
            if a.tier != 610 or not approved:
                p.error("model-selected inputs are limited to the nonempty 10M tier")
        result = build(
            a.pool,
            a.folder,
            a.panels,
            tier=a.tier,
            strict=approved is None,
            selected=approved,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
