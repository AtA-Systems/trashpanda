"""Private S2 10M streams. Inputs are curated in order; no source URLs are opened.

Offsets and exclusive ends count bytes. A cursor counts all inspected rows,
including cap rejects; resume a partial from its original source before advancing.
"""

import json
import os
import struct
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import cycle, groupby, islice
from pathlib import Path

from scripts.ms6_s2_prepare import MAP, partition, sha

LANG = {"eng": "en", "spa": "es"}
UPDATES = {"train": 610, "valid": 32}
ORDER = (5,) * 2 + (7,) * 5 + (9,) * 3
UPDATE = 32 * 512
FIELDS = [
    "lang",
    "split",
    "domain",
    "date",
    "id",
    "confidence",
    "score_register",
    "sha256",
    "score",
    "url",
    "row",
]


def _paths(folder, lang, split):
    if lang not in LANG or split not in UPDATES:
        raise ValueError("invalid language or split")
    stem = f"{LANG[lang]}.{split}"
    return [folder / (stem + ext) for ext in (".bin", ".ends", ".json", ".json.sha256")]


def _metadata(doc, lang, split, band, seen):
    if not all(doc.get(k) for k in FIELDS):
        raise ValueError("missing provenance")
    if (
        doc["lang"] != lang
        or doc["split"] != split
        or partition(doc["domain"]) != split
        or type(doc["score"]) is not int
        or doc["score"] not in (band, band + 1)
        or type(doc["row"]) is not int
        or doc["row"] < 1
    ):
        raise ValueError("wrong partition, language, band or ordinal")
    if doc["sha256"] in seen:
        raise ValueError("duplicate document")
    seen.add(doc["sha256"])
    return {k: doc[k] for k in FIELDS}


def _check_windows(ends):
    start = capacity = 0
    for end in ends:
        while start < end:
            stop = min(end, start + 512 - start % 512)
            capacity += (stop - start) // 11
            start = stop
            if start % 512 == 0:
                if capacity < 7:
                    raise ValueError("insufficient reader mask capacity")
                capacity = 0
    if start % 512:
        raise ValueError("incomplete window")


def _build(lang, split, by_band, replay=None, *, updates=None):
    """Replay the same selection and offsets from recorded lengths when verifying."""
    if set(by_band) != {5, 7, 9}:
        raise ValueError("expected bands 5, 7, 9")
    streams = {b: iter(rows) for b, rows in by_band.items()}
    cursors = {str(b): {"inspected": 0, "partial": None} for b in streams}
    updates = UPDATES[split] if updates is None else updates
    if updates != UPDATES[split] and not (split == "train" and updates == 6100):
        raise ValueError("unsupported tier")
    total = updates * UPDATE
    cap = total // 100 if split == "train" else None
    reserved, emitted = Counter(), Counter()
    seen, active = set(), {}
    documents, fragments, ends = [], [], []
    data = bytearray()
    schedule = islice(cycle(ORDER), updates)
    for band, run in groupby(schedule):
        remaining = len(list(run)) * UPDATE
        cursor = cursors[str(band)]
        while remaining:
            if band not in active:
                doc = next(streams[band], None)
                if doc is None:
                    raise ValueError(f"shortage in band {band}")
                meta = _metadata(doc, lang, split, band, seen)
                cursor["inspected"] += 1
                raw = doc["text"].encode() if replay is None else None
                size = len(raw) if raw is not None else doc["bytes"]
                if type(size) is not int or size <= 0:
                    raise ValueError("invalid document length")
                if raw is not None and sha(raw) != meta["sha256"]:
                    raise ValueError("document hash mismatch")
                domain = meta["domain"]
                meta.update(bytes=size, band=band, used=0)
                index = len(documents)
                documents.append(meta)
                # Charge even the unseen suffix before another band can claim it.
                effective_cap = cap
                if split == "train" and len(data) < UPDATE * UPDATES["train"]:
                    effective_cap = UPDATE * UPDATES["train"] // 100
                if (
                    effective_cap is not None
                    and reserved[domain] + size > effective_cap
                ):
                    meta["rejected"] = "domain_cap"
                    continue
                reserved[domain] += size
                active[band] = index, raw

            index, raw = active[band]
            meta = documents[index]
            offset = meta["used"]
            length = min(remaining, meta["bytes"] - offset)
            start = len(data)
            if raw is not None:
                data.extend(raw[offset : offset + length])
            else:
                data.extend(replay[start : start + length])
            fragments.append(
                {"document": index, "start": start, "offset": offset, "length": length}
            )
            ends.append(len(data))
            emitted[meta["domain"]] += length
            remaining -= length
            meta["used"] += length
            if meta["used"] == meta["bytes"]:
                del active[band]
                cursor["partial"] = None
            else:
                cursor["partial"] = {"document": index, "offset": meta["used"]}

    if len(data) != total or (replay is not None and len(replay) != total):
        raise ValueError("wrong stream length")
    _check_windows(ends)
    boundaries = struct.pack(f"<{len(ends)}q", *ends)
    manifest = {
        "version": "S2-100M-v1" if updates == 6100 else "S2-10M-v1",
        "lang": lang,
        "split": split,
        "map_sha256": MAP[lang],
        "updates": updates,
        "bytes": total,
        "domain_cap": cap,
        "domains": {d: {"bytes": n, "share": n / total} for d, n in emitted.items()},
        "documents": documents,
        "fragments": fragments,
        "cursors": cursors,
        "bin_sha256": sha(data),
        "ends_sha256": sha(boundaries),
    }
    return data, boundaries, manifest


def _encode(manifest):
    return (
        json.dumps(manifest, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def _checksum(blob):
    return (sha(blob) + "\n").encode()


def _private_open(path, flags):
    return os.open(path, flags, 0o600)


def pack(
    folder: Path,
    lang: str,
    split: str,
    by_band: dict[int, Iterable[dict]],
    *,
    updates=None,
):
    """Write a new private bundle, checksum last. Return its manifest."""
    paths = _paths(folder, lang, split)
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    data, ends, manifest = _build(lang, split, by_band, updates=updates)
    blob = _encode(manifest)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    created = []
    try:
        for path, content in zip(
            paths, (data, ends, blob, _checksum(blob)), strict=True
        ):
            with open(path, "xb", opener=_private_open) as out:
                created.append(path)
                out.write(content)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return manifest


def verify(folder: Path, lang: str, split: str):
    """Check integrity and layout offline. Absent suffixes/rejects require source replay."""
    binary, ends, metadata, checksum = _paths(folder, lang, split)
    blob = metadata.read_bytes()
    if _checksum(blob) != checksum.read_bytes():
        raise ValueError("manifest checksum mismatch")
    manifest = json.loads(blob)
    bands = {5: [], 7: [], 9: []}
    for doc in manifest["documents"]:
        bands[doc["band"]].append(doc)
    data, boundaries, expected = _build(
        lang, split, bands, binary.read_bytes(), updates=manifest["updates"]
    )
    if boundaries != ends.read_bytes() or _encode(expected) != blob:
        raise ValueError("stream or layout mismatch")
    pieces = defaultdict(bytearray)
    for fragment in expected["fragments"]:
        start = fragment["start"]
        pieces[fragment["document"]].extend(data[start : start + fragment["length"]])
    for index, raw in pieces.items():
        doc = expected["documents"][index]
        if len(raw) == doc["bytes"] and sha(raw) != doc["sha256"]:
            raise ValueError("packed document hash mismatch")
    return manifest
