"""COG-EXP-039. No allocation, retries, recovery or grading in the VM CLI.

Controller (scripts.ms8_gguf_he): prepare(local_tokenizer_json, new_panel)
returns a digest. Transfer only that private panel, not HumanEval records.
VM: python3 -I scripts/ms8_gguf_he.py --panel FILE --sha256 DIGEST --run NEW_DIR
Controller: score(run_dir, local_tokenizer_json, verified_wasi_assets).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import ms8_gguf_code as code
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ms8_gguf_code as code

g = code.g
N = 164
CAP = 768
LOG_LIMIT = 512 * 1024**2
TOKENIZER_SHA = "19564a48c4f71a2a1b937cce34c737a1e662b171c5f5d7edf641a15cd896f07d"


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    # Exclusive, no resume. A torn last file cannot qualify for grading.
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def validate(panel):
    g.require(type(panel) is list and len(panel) == N, "panel size")
    for i, task in enumerate(panel):
        g.require(
            set(task) == {"task_id", "text", "ids"}
            and task["task_id"] == f"HumanEval/{i}"
            and isinstance(task["text"], str)
            and task["text"].strip(),
            "task fields or order",
        )
        ids = task["ids"]
        g.require(
            type(ids) is list
            and 8 < len(ids) <= 2048 - CAP
            and all(type(t) is int and t >= 0 for t in ids)
            and ids[:3] == [151644, 872, 198]
            and ids[-5:] == [151645, 198, 151644, 77091, 198],
            "direct IDs or context budget",
        )
    return panel


def reference(tokenizer_json, rows):
    import tokenizers

    from . import ms8_humaneval as he

    raw = Path(tokenizer_json).read_bytes()
    g.require(
        tokenizers.__version__ == "0.22.2" and digest(raw) == TOKENIZER_SHA,
        "reference tokenizer pin",
    )
    tokenizer = tokenizers.Tokenizer.from_str(raw.decode())

    def direct(text):
        return tokenizer.encode(code.render(text), add_special_tokens=False).ids

    g.require(direct(g.SMOKE) == list(g.DIRECT_IDS), "037 smoke mismatch")
    panel = []
    for row in rows:
        text = he.prompt(row)
        panel.append({"task_id": row["task_id"], "text": text, "ids": direct(text)})
    return validate(panel)


def prepare(tokenizer_json, new_panel):
    from . import ms8_humaneval as he

    data = encode(reference(tokenizer_json, he.items()))
    save(Path(new_panel), data)
    return digest(data)


def preflight(call, panel):
    def check(text, ids):
        tokens = call(
            "/tokenize", {"content": text, "add_special": False, "parse_special": True}
        )["tokens"]
        g.require(
            tokens == ids and all(type(t) is int for t in tokens), "token mismatch"
        )

    check("<|endoftext|>", [151643])
    for task in validate(panel):
        check(code.render(task["text"]), task["ids"])


def payload(task):
    return dict(code.payload(task["ids"]), n_predict=CAP)


def first_trace(full, request):
    # Earlier microbatches can omit logits. Check all assignments, then require
    # complete operations on the final prefill graph and first decode graph.
    marker = "## SPLIT #0:"
    parts = request.rsplit(marker, 2)
    g.require(len(parts) == 3, "missing first request graphs")
    return g.scheduler(full, marker + marker.join(parts[1:]))


def generate(panel, output, call, log, samples, report, start):
    report["panel_sha256"] = digest(encode(panel))
    preflight(call, panel)
    print(f"preflight {N}/{N}", file=sys.stderr, flush=True)
    hashes = report["record_sha256"] = []
    for i, task in enumerate(panel):
        body = payload(task)
        offset = log.stat().st_size
        g.require(offset < LOG_LIMIT, "log budget")
        begin = time.monotonic()
        response = call("/completion", body)
        end = time.monotonic()
        size = log.stat().st_size
        record = encode(
            {
                "task_id": task["task_id"],
                "request": body,
                "response": response,
                "start_seconds_since_launch": begin - start,
                "request_seconds": end - begin,
                "log_offset": offset,
                "log_end": size,
            }
        )
        save(output / f"{i:03}.json", record)
        hashes.append(digest(record))
        g.require(size < LOG_LIMIT, "log budget")
        g.validate_completion(body, response)
        if i == 0:
            g.require(
                any(begin <= t <= end for t, _, _ in samples), "no generation sample"
            )
            with log.open("rb") as stream:
                raw = stream.read(size)
            report["first_scheduler"] = first_trace(
                raw.decode(errors="replace"), raw[offset:].decode(errors="replace")
            )
        print(f"validated {i + 1}/{N}", file=sys.stderr, flush=True)


def bounded_server(*args, **kwargs):
    # Limit only the server, not the earlier multi-GiB verified asset writes.
    # No preexec_fn. The dedicated CLI hasn't started the monitor thread yet.
    import resource

    g.require(threading.active_count() == 1, "requires dedicated process")
    limit = resource.RLIMIT_FSIZE
    old = resource.getrlimit(limit)
    g.require(old[0] == resource.RLIM_INFINITY or old[0] >= LOG_LIMIT, "file limit")
    resource.setrlimit(limit, (LOG_LIMIT, old[1]))
    try:
        return subprocess.Popen(*args, **kwargs)
    finally:
        resource.setrlimit(limit, old)


def lifecycle(panel, output):
    # Load a private module namespace: no changes to 038 globals, even on error.
    spec = importlib.util.spec_from_file_location(code.__name__ + "_he", code.__file__)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.TIMEOUT = 3600  # 767 decode intervals at 0.25/s plus prefill
    runner.subprocess = SimpleNamespace(**vars(subprocess))
    runner.subprocess.Popen = bounded_server
    runner.generate = lambda *args: generate(panel, output, *args)

    def archive(log, dest, key, report):
        full = code.archive(log, dest, key, report)
        # Even if the server ignored EFBIG, never accept a clipped log.
        g.require(log.stat().st_size < LOG_LIMIT, "log budget")
        return full

    runner.archive = archive
    return runner


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    g.require(sys.flags.isolated and os.geteuid() != 0, "use unprivileged python3 -I")
    g.require(
        args.panel.is_file() and not args.panel.stat().st_mode & 0o077,
        "private panel required",
    )
    data = args.panel.read_bytes()
    g.require(digest(data) == args.sha256, "panel digest")
    panel = validate(json.loads(data))
    g.require(encode(panel) == data, "noncanonical panel")
    output = args.run.absolute()
    lifecycle(panel, output).main(["--run", str(output)])


def score(run_dir, tokenizer_json, assets):
    """Controller only. Reconstruct inputs and check every record before WASI."""
    from . import ms8_humaneval as he
    from . import ms8_wasi

    root = Path(run_dir)
    report = json.loads((root / "report.json").read_bytes())
    g.require(
        report["status"] == "generation_complete_ungraded"
        and report["first_scheduler"]
        and report["full_splits_nodes"]
        and len(report["record_sha256"]) == N,
        "incomplete run",
    )
    rows = he.items()
    panel = reference(tokenizer_json, rows)
    g.require(report["panel_sha256"] == digest(encode(panel)), "panel digest")
    answers = []
    for i, task in enumerate(panel):
        data = (root / f"{i:03}.json").read_bytes()
        g.require(digest(data) == report["record_sha256"][i], "record digest")
        record = json.loads(data)
        body = payload(task)
        g.require(
            record["task_id"] == task["task_id"]
            and encode(record["request"]) == encode(body),
            "request mismatch",
        )
        g.validate_completion(body, record["response"])
        answers.append(record["response"])

    verdicts = {}
    for row, response in zip(rows, answers, strict=True):
        source = he.extract(response["content"], row)
        verdict = ms8_wasi.grade(source, row["test"], row["entry_point"], assets)
        g.require(
            verdict in ("pass", "assertion", "syntax", "timeout", "runtime"),
            "invalid verdict",
        )
        verdicts[row["task_id"]] = verdict
    return {
        "n": N,
        "correct": list(verdicts.values()).count("pass"),
        "capped": sum(r["stop_type"] == "limit" for r in answers),
        "verdicts": verdicts,
    }


if __name__ == "__main__":
    main()
