"""Stream pinned BigCode Python edits into private, unverified candidate shards.

Requires curl and zstd. Never import or execute source records. Repository license
labels are a preliminary filter, not clearance for training or redistribution.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

SOURCES = {
    "commitpackft": "fc56fe33c030c6daa414c2b112c932b8eed085e6",
    "commitpack": "5eee2c845bf88dbffcafedb6e80d2a72a43fe575",
}
LICENSES = {
    "mit",
    "isc",
    "bsd-2-clause",
    "bsd-3-clause",
    "apache-2.0",
    "cc0-1.0",
    "unlicense",
}
FIELDS = (
    "commit",
    "subject",
    "old_file",
    "new_file",
    "old_contents",
    "new_contents",
    "license",
)
RESERVE = 2 * 1024**3
VERSION = 1


def select(x):
    if x.get("license") not in LICENSES:
        return "license"
    if x.get("lang") != "Python" or not all(
        isinstance(x.get(k), str) for k in (*FIELDS, "repos")
    ):
        return "schema"
    if not re.fullmatch("[a-f0-9]{40}", x["commit"]):
        return "commit"
    names = sorted(set(x["repos"].split(",")))
    if len(names) > 32 or not all(re.fullmatch(r"[\w.-]+/[\w.-]+", k) for k in names):
        return "aliases"
    old, new = x["old_contents"], x["new_contents"]
    if (
        not old.strip()
        or not new.strip()
        or not x["subject"].strip()
        or old.strip() == new.strip()
    ):
        return "empty_or_unchanged"
    if not all(x[k].endswith(".py") for k in ("new_file", "old_file")):
        return "path"
    if len(old.encode()) + len(new.encode()) > 32768 or len(x["subject"]) > 512:
        return "length"
    return {**{k: x[k] for k in FIELDS}, "repos": names}


def sources(count):
    for name, rev in SOURCES.items():
        url = f"https://huggingface.co/api/datasets/bigcode/{name}/revision/{rev}?blobs=true"
        with urllib.request.urlopen(url, timeout=45) as stream:
            meta = json.load(stream)
        if meta["sha"] != rev:
            raise ValueError("revision mismatch")
        paths = sorted(
            (
                f
                for f in meta["siblings"]
                if f["rfilename"].startswith("data/python/")
                and f["rfilename"].endswith(".jsonl")
            ),
            key=lambda f: f["rfilename"],
        )
        if len(paths) != (1 if name == "commitpackft" else 458):
            raise ValueError("unexpected inventory")
        # A coprime stride spreads early acquisitions across the complete inventory.
        for i in range(1 if name == "commitpackft" else count):
            f = paths[(i * 97) % len(paths)]
            filename = f["rfilename"]
            yield {
                "url": f"https://huggingface.co/datasets/bigcode/{name}/resolve/{rev}/{filename}?download=true",
                "size": f["size"],
                "sha256": f["lfs"]["sha256"],
                "name": name + "-" + Path(filename).stem,
            }


@contextmanager
def stream_source(spec, cache):
    path = cache and cache / (spec["name"] + ".jsonl")
    if path and path.is_file():
        with path.open("rb") as f:
            yield f
        return
    with subprocess.Popen(
        [
            "curl",
            "-q",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--connect-timeout",
            "20",
            "--max-time",
            "240",
            spec["url"],
        ],
        stdout=subprocess.PIPE,
    ) as proc:
        with proc.stdout as f:
            yield f
        status = proc.wait()
        if status in (18, 28, 52, 55, 56, 92):
            raise ConnectionError(f"interrupted download: {spec['name']} ({status})")
        if status:
            raise RuntimeError("download failed: " + spec["name"])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire(folder, spec, cache=None):
    name = spec["name"]
    data = folder / (name + ".jsonl.zst")
    receipt = folder / (name + ".json")
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if (
            info["version"] != VERSION
            or info["source"] != spec
            or digest(data) != info["compressed_sha256"]
        ):
            raise ValueError("cached shard mismatch")
        return info
    counts = Counter()
    h = hashlib.sha256()
    size = 0
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        z = Path(tmp) / "records.zst"
        with (
            stream_source(spec, cache) as raw,
            z.open("wb") as out,
            subprocess.Popen(
                ["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=out
            ) as proc,
        ):
            with proc.stdin as writer:
                for i, line in enumerate(raw):
                    if (
                        i % 256 == 0
                        and shutil.disk_usage(folder).free < RESERVE + 64 * 1024**2
                    ):
                        raise OSError("disk reserve reached")
                    size += len(line)
                    h.update(line)
                    if size > spec["size"]:
                        raise ValueError("oversized source")
                    if len(line) > 1024**2:
                        counts["oversized_row"] += 1
                        continue
                    if not line.endswith(b"\n") and size < spec["size"]:
                        raise ConnectionError("incomplete final line")
                    result = select(json.loads(line))
                    if isinstance(result, str):
                        counts[result] += 1
                        continue
                    counts["kept"] += 1
                    writer.write(
                        (
                            json.dumps(
                                result, ensure_ascii=False, separators=(",", ":")
                            )
                            + "\n"
                        ).encode()
                    )
            if proc.wait():
                raise RuntimeError("compression failed")
        if size != spec["size"] or h.hexdigest() != spec["sha256"]:
            raise ValueError("source digest mismatch")
        info = {
            "version": VERSION,
            "source": spec,
            "rows": sum(counts.values()),
            "counts": dict(counts),
            "compressed_sha256": digest(z),
            "bytes": z.stat().st_size,
        }
        record = Path(tmp) / "receipt.json"
        record.write_text(json.dumps(info, indent=2) + "\n")
        z.replace(data)
        record.replace(receipt)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--shards", type=int, required=True, help="0–458 raw shards, plus CommitPackFT"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="optional verified local source files named after shard stems",
    )
    args = parser.parse_args()
    if not 0 <= args.shards <= 458:
        parser.error("choose 0–458 shards")
    os.umask(0o077)
    args.folder.mkdir(parents=True, exist_ok=True)
    total = kept = 0
    for spec in sources(args.shards):
        # Retrying curl inside a pipe would append a second copy to a partial row.
        # Discard the whole temporary shard before retrying a broken transport.
        for attempt in range(3):
            try:
                info = acquire(args.folder, spec, args.cache)
                break
            except ConnectionError:
                if attempt == 2 or args.cache is not None:
                    raise
                time.sleep(2 ** (attempt + 1))
        total += info["rows"]
        kept += info["counts"].get("kept", 0)
        print(spec["name"], total, kept, info["bytes"], flush=True)


if __name__ == "__main__":
    main()
