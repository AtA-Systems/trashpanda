"""One offline citation application. The scoring key is never read by the run command."""

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from trashpanda.cognition import reader_models, readers
from trashpanda.cognition.readers import NoAnswer, Quote, Source, render


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def requests(path):
    docs = json.loads(path.read_bytes())
    if not isinstance(docs, list) or not docs:
        raise ValueError("Expected a nonempty document list")
    seen = set()
    for doc in docs:
        if set(doc) != {"source_id", "url", "passage", "questions"}:
            raise ValueError("Supply only source_id, url, passage, questions")
        source = Source(doc["source_id"], doc["url"], doc["passage"])
        if source.source_id in seen:
            raise ValueError("Duplicate source ID")
        seen.add(source.source_id)
        qs = doc["questions"]
        if (
            not isinstance(qs, list)
            or not qs
            or not all(isinstance(q, str) and q.strip() for q in qs)
        ):
            raise ValueError("Expected nonempty questions")
        for index, q in enumerate(qs):
            yield source, index, q


def identity(path):
    return {
        "format": "s2k-v1",
        "requests": sha(path),
        "runner": sha(__file__),
        "consumer": sha(readers.__file__),
        "adapters": sha(reader_models.__file__),
        "threads": 2,
        "batch": 1,
        "seed": 11,
        "device": "cpu",
    }


def emit(stream, row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(path, models, reader_id, output):
    import torch
    import transformers

    if reader_id not in reader_models.PINS:
        raise ValueError("Unknown reader")
    common = identity(path)
    rows = list(requests(path))
    if common["requests"] != sha(path):
        raise ValueError("Request file changed during loading")
    torch.set_num_threads(2)
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{reader_id}.jsonl"
    with destination.open("x", encoding="utf-8") as stream:
        started = time.monotonic()
        try:
            reader = reader_models.load_reader(reader_id, models)
            loaded = time.monotonic()
            if (
                reader.reader_id != reader_id
                or reader.supports_no_answer
                is not reader_models.SUPPORTS_NO_ANSWER[reader_id]
            ):
                raise ValueError("Wrong reader or capabilities loaded")
        except Exception as exc:
            emit(
                stream,
                {"reader": reader_id, "common": common, "error": type(exc).__name__},
            )
            raise
        pins = reader_models.PINS[reader_id]
        header = {
            "common": common,
            "reader": reader.reader_id,
            "git_commit": revision(),
            "hf_hub_offline": os.getenv("HF_HUB_OFFLINE"),
            "rss_unit": {"Linux": "KiB", "Darwin": "bytes"}.get(
                platform.system(), "native"
            ),
            "supports_no_answer": reader.supports_no_answer,
            "pins": pins,
            "weight_bytes": sum(
                (models / reader_id / n).stat().st_size
                for n in pins
                if n.endswith((".bin", ".safetensors"))
            ),
            "load_seconds": loaded - started,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
        }
        emit(stream, header)
        print(f"{reader_id}: supports_no_answer={reader.supports_no_answer}")
        if not header["supports_no_answer"]:
            print("This reader always proposes a quote, even when the fact is absent.")
        for source, index, q in rows:
            item = {"source_id": source.source_id, "index": index}
            try:
                start = time.monotonic()
                result = reader.answer(source.passage, q)
                elapsed = time.monotonic() - start
                display = render(
                    source, result, supports_no_answer=header["supports_no_answer"]
                )
                item.update(
                    result=asdict(result),
                    display=display,
                    seconds=elapsed,
                    cache_bytes=reader.cache_bytes,
                )
            except Exception as exc:
                emit(stream, {**item, "error": type(exc).__name__})
                raise
            emit(stream, item)
            print(q, json.dumps(display, ensure_ascii=False))
        del reader
        emit(
            stream,
            {
                "count": len(rows),
                "seconds": time.monotonic() - started,
                "peak_rss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "os": platform.system(),
            },
        )
    return destination


def replay(path, receipt):
    """Rebuild every display from the saved adapter response, without opening weights."""
    with receipt.open(encoding="utf-8") as stream:
        lines = [json.loads(line) for line in stream]
    rows = list(requests(path))
    if len(lines) != len(rows) + 2 or lines[-1].get("count") != len(rows):
        raise ValueError("Incomplete or extra results")
    header = lines[0]
    reader_id = header["reader"]
    if (
        header["common"] != identity(path)
        or header["pins"] != reader_models.PINS[reader_id]
    ):
        raise ValueError("Code, requests or pins changed")
    if header["supports_no_answer"] is not reader_models.SUPPORTS_NO_ANSWER[reader_id]:
        raise ValueError("Incorrect capability declaration")
    for (source, index, _), item in zip(rows, lines[1:-1], strict=True):
        if (source.source_id, index) != (
            item["source_id"],
            item["index"],
        ) or "error" in item:
            raise ValueError("Unexpected request or error")
        raw = item["result"]
        result = NoAnswer() if raw == {} else Quote(**raw)
        if (
            render(source, result, supports_no_answer=header["supports_no_answer"])
            != item["display"]
        ):
            raise ValueError("Citation replay mismatch")
    return header, lines[1:-1], lines[-1]


def validate_key(path, key):
    """Offline panel checks only; a reviewer must still validate the facts."""
    docs = json.loads(path.read_bytes())
    pairs = {}
    if (
        key["requests"] != sha(path)
        or len(docs) != 12
        or set(key["answers"]) != {d["source_id"] for d in docs}
    ):
        raise ValueError("Wrong request panel")
    for doc in docs:
        record = key["answers"][doc["source_id"]]
        ranges = record["ranges"]
        qs = doc["questions"]
        if len(qs) != 4 or len(set(qs)) != 4 or len(ranges) != 4 or ranges[-1] != []:
            raise ValueError(
                "Expected shared, second, paraphrase and unsupported questions"
            )
        text = doc["passage"]
        answers = []
        for candidates in ranges[:3]:
            if not candidates:
                raise ValueError("A supported question needs a source range")
            values = set()
            for a, b in candidates:
                if (
                    type(a) is not int
                    or type(b) is not int
                    or not 0 <= a < b <= len(text)
                    or not text[a:b].strip()
                ):
                    raise ValueError("Invalid answer range")
                values.add(text[a:b])
            answers.append(values)
        if ranges[0] != ranges[2] or answers[0] & answers[1]:
            raise ValueError("Inconsistent answer key")
        pairs.setdefault(record["pair"], []).append((qs[0], answers[0], record["kind"]))
    kinds = []
    for members in pairs.values():
        if len(members) != 2:
            raise ValueError("Expected document pairs")
        (q, a, k), (other, b, kind) = members
        if q != other or a & b or k != kind:
            raise ValueError("Invalid paired contrast")
        kinds.append(k)
    if sorted(kinds) != ["date", "date", "name", "name", "quantity", "quantity"]:
        raise ValueError("Expected two pairs of each answer kind")


def compare(path, output, key_path):
    key = json.loads(key_path.read_bytes())
    validate_key(path, key)
    report = {"key": sha(key_path), "requests": sha(path), "readers": {}}
    environment = None
    for reader_id in reader_models.PINS:
        header, items, footer = replay(path, output / f"{reader_id}.jsonl")
        settings = tuple(
            header[k]
            for k in (
                "git_commit",
                "hf_hub_offline",
                "rss_unit",
                "machine",
                "python",
                "torch",
                "transformers",
            )
        )
        if environment is not None and settings != environment:
            raise ValueError("Different execution environments")
        environment = settings
        if header["reader"] != reader_id:
            raise ValueError("Reader identity mismatch")
        traces = {}
        correct = [0] * 4
        refusals = 0
        both = 0
        for item in items:
            source_id = item["source_id"]
            j = item["index"]
            record = key["answers"][source_id]
            answer = item["result"]
            expected = record["ranges"][j]
            hit = (
                ([answer["start"], answer["end"]] in expected)
                if answer
                else not expected
            )
            refusals += int(not answer and bool(expected))
            correct[j] += int(hit)
            trace = traces.setdefault(
                source_id,
                {"pair": record["pair"], "kind": record["kind"], "correct": []},
            )
            trace["correct"].append(hit)
            if j == 2:
                both += int(hit and trace["correct"][0])
        report["readers"][reader_id] = {
            "header": header,
            "cost": {
                **footer,
                "median_first_seconds": statistics.median(
                    item["seconds"] for item in items if item["index"] == 0
                ),
                "median_followup_seconds": statistics.median(
                    item["seconds"] for item in items if item["index"] > 0
                ),
                "peak_cache_bytes": max(item["cache_bytes"] for item in items),
            },
            "direct": sum(correct[:2]),
            "paraphrase": correct[2],
            "both_wordings": both,
            "unsupported_declines": correct[3],
            "unsupported_quotes": 12 - correct[3],
            "supported_declines": refusals,
            "shared_by_kind": {
                kind: sum(t["correct"][0] for t in traces.values() if t["kind"] == kind)
                for kind in ("name", "date", "quantity")
            },
            "traces": traces,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "replay", "compare"):
        p = commands.add_parser(name)
        p.add_argument("requests", type=Path)
        if name == "run":
            p.add_argument("--reader", required=True, choices=reader_models.PINS)
            p.add_argument("--models", required=True, type=Path)
        if name == "replay":
            p.add_argument("receipt", type=Path)
        else:
            p.add_argument("--output", required=True, type=Path)
        if name == "compare":
            p.add_argument("--key", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        print(run(args.requests, args.models, args.reader, args.output))
    elif args.command == "replay":
        header, rows, _ = replay(args.requests, args.receipt)
        print(header["reader"], len(rows), "responses verified")
    else:
        print(json.dumps(compare(args.requests, args.output, args.key), indent=2))


if __name__ == "__main__":
    main()
