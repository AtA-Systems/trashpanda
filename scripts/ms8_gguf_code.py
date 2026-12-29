"""COG-EXP-038: three fixed, independent turns on one server.

VM: python3 -I scripts/ms8_gguf_code.py --run NEW_PRIVATE_DIRECTORY
Never execute answers here. Only score() on a separate controller uses WASI.
"""

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

if __package__:
    from . import ms8_gguf as g
    from . import ms8_gguf_driver as driver
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ms8_gguf as g
    import ms8_gguf_driver as driver

CAP = 256
TIMEOUT = 1800
PROMPTS = (
    (
        "Python code only. Define bill_pages(sizes): return total pages for a list of "
        "nonnegative file sizes in bytes. Round each file up separately to 4096-byte "
        "pages; empty files cost zero."
    ),
    (
        "Python code only. Define live_flags(events): process a list of (name, enabled) "
        "pairs. Return a list of enabled names in activation order. Repeated enables keep position; "
        "disable removes if present; reactivation goes last."
    ),
    (
        "Python code only. Define retry_at(events, gap): given time-sorted (second, key) "
        "pairs and positive integer gap, return a list of accepted indices (zero-based) in order. "
        "Accept each key first time, then only gap or more seconds after its last acceptance."
    ),
)


# COG-EXP-037 reference tokenizer.json (19564a48...896f07d), tokenizers 0.22.2.
# Encode render(text), add_special_tokens=False. No reference dependency on VM.
# fmt: off
IDS = (
    (151644, 872, 198, 30280, 2038, 1172, 13, 18614, 4031, 21655, 1141, 4756,
     1648, 470, 2790, 6816, 369, 264, 1140, 315, 2477, 42224, 1034, 12282,
     304, 5820, 13, 17097, 1817, 1034, 705, 25156, 311, 220, 19, 15, 24, 21,
     53952, 6816, 26, 4287, 3542, 2783, 7168, 13, 151645, 198, 151644, 77091, 198),
    (151644, 872, 198, 30280, 2038, 1172, 13, 18614, 3887, 14130, 50496, 1648,
     1882, 264, 1140, 315, 320, 606, 11, 8970, 8, 13530, 13, 3411, 264, 1140, 315, 8970, 5036,
     304, 15099, 1973, 13, 1032, 41954, 20081, 2506, 2309, 26, 11156, 28160,
     421, 3042, 26, 312, 23002, 5780, 1537, 13, 151645, 198, 151644, 77091, 198),
    (151644, 872, 198, 30280, 2038, 1172, 13, 18614, 22683, 3752, 50496, 11,
     12929, 1648, 2661, 882, 1331, 13595, 320, 5569, 11, 1376, 8, 13530, 323,
     6785, 7546, 12929, 11, 470, 264, 1140, 315, 11666, 14937, 320, 14154, 5980, 8, 304,
     1973, 13, 20829, 1817, 1376, 1156, 882, 11, 1221, 1172, 12929, 476, 803,
     6486, 1283, 1181, 1537, 25505, 13, 151645, 198, 151644, 77091, 198),
)
# fmt: on


def render(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def payload(ids):
    # g.fixed_prompt(direct=True) is smoke-only. Test parity except input and cap.
    return {
        "prompt": list(ids),
        "n_predict": CAP,
        "seed": 42,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
        "stream": False,
        "return_tokens": True,
        "ignore_eos": False,
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }


def preflight(call):
    # Check the entire panel before spending any generation budget.
    def check(text, expected):
        result = call(
            "/tokenize", {"content": text, "add_special": False, "parse_special": True}
        )["tokens"]
        g.require(
            result == list(expected) and all(type(i) is int for i in result),
            "reference tokenizer mismatch",
        )

    check("<|endoftext|>", (151643,))
    g.require(len(PROMPTS) == len(IDS) == 3, "panel size")
    for text, ids in zip(PROMPTS, IDS):
        g.require(8 < len(ids) <= 2048 - CAP, "context budget")
        check(render(text), ids)


def complete(port, key, body):
    # g.request hard-codes 180 s. 255 decode intervals at 0.25/s need ~1020 s.
    conn = http.client.HTTPConnection(g.HOST, port, timeout=TIMEOUT)
    try:
        conn.request(
            "POST",
            "/completion",
            json.dumps(body).encode(),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        g.require(response.status == 200, f"completion HTTP {response.status}")
        data = response.read(2**20 + 1)
        g.require(len(data) <= 2**20, "oversized response")
        result = json.loads(data)
        json.dumps(result, allow_nan=False)  # Never poison the partial report.
        return result
    finally:
        conn.close()


def generate(call, log, samples, report, start):
    preflight(call)
    rows = report["turns"] = []
    for text, ids in zip(PROMPTS, IDS):
        offset = log.stat().st_size
        body = payload(ids)
        row = {"user": text, "request": body, "log_offset": offset, "validated": False}
        rows.append(row)
        begin = time.monotonic()
        row["start_seconds_since_launch"] = begin - start
        try:
            row["response"] = call("/completion", body)
        finally:
            end = time.monotonic()
            row["request_seconds"] = end - begin
            row["log_end"] = log.stat().st_size
        g.validate_completion(body, row["response"])
        row["validated"] = True
        g.require(any(begin <= t <= end for t, _, _ in samples), "no generation sample")
        if len(rows) == 1:
            raw = log.read_bytes()[: row["log_end"]]
            report["first_scheduler"] = g.scheduler(
                raw.decode(errors="replace"), raw[offset:].decode(errors="replace")
            )


def archive(log, output, key, report):
    # b13712 can log a masked key suffix. Preserve byte offsets in the archive.
    raw = log.read_bytes().replace(key.encode(), b"*" * len(key))
    raw = re.sub(rb"(api_keys: \*+)([0-9a-f]+)", lambda m: m[1] + b"*" * len(m[2]), raw)
    with (output / "server.log").open("xb") as out:
        os.fchmod(out.fileno(), 0o600)
        out.write(raw)
    report["log_sha256"] = hashlib.sha256(raw).hexdigest()
    return raw.decode(errors="replace")


def pilot(root, output, device, report, key):
    server, env = g.prepare(root, device, report)
    (root / "key").write_text(key + "\n")
    with socket.socket() as sock:
        sock.bind((g.HOST, 0))
        port = sock.getsockname()[1]
    argv = report["argv"] = [server, *g.options(port), "--timeout", str(TIMEOUT)]
    current = report["before_launch"] = g.gpu()
    g.require(
        current["uuid"] == device["uuid"] and current["free_mib"] >= 14000,
        "T4 unavailable",
    )
    log = root / "server.log"
    samples = []
    stop = threading.Event()
    start = time.monotonic()
    with log.open("xb") as out:
        proc = subprocess.Popen(
            argv,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    watcher = threading.Thread(
        target=g.monitor, args=(proc, device, samples, stop), daemon=True
    )

    def alive():
        g.require(
            proc.poll() is None and not stop.is_set(), "server or monitor stopped"
        )

    def call(path, body=None):
        alive()
        if path == "/completion":
            return complete(port, key, body)
        return g.request(port, key, path, body)

    try:
        watcher.start()
        while True:
            g.require(time.monotonic() - start < 600, "server readiness timeout")
            try:
                if call("/health") == {"status": "ok"}:
                    break
            except ConnectionRefusedError:
                pass
            time.sleep(0.4)
        report["startup_seconds"] = time.monotonic() - start
        startup = log.read_text(errors="replace")
        g.require(
            re.search(
                rf"listening on http://(?:localhost|127\.0\.0\.1):{port}$",
                startup,
                re.MULTILINE,
            ),
            "missing loopback listener",
        )
        report["storage"] = g.placement(startup)
        report["startup_splits_nodes"] = g.assignments(startup)
        generate(call, log, samples, report, start)
        alive()
    finally:
        stop.set()
        if watcher.ident is not None:
            watcher.join(12)
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        report["samples_seconds_gpu_used_mib_server_hwm_kib"] = [
            (t - start, used, rss) for t, used, rss in samples
        ]
        full = archive(log, output, key, report)
    g.require(proc.returncode in (0, -15), "unclean server exit")
    report["sampled_device_peak_mib"] = max(used for _, used, _ in samples)
    report["server_hwm_kib"] = max(rss for _, _, rss in samples)
    g.placement(full)
    # Later requests can reuse graphs. Check every emitted assignment regardless.
    report["full_splits_nodes"] = g.assignments(full)
    report["status"] = "generation_complete_ungraded"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, metavar="NEW_DIRECTORY")
    output = parser.parse_args(argv).run.absolute()
    g.require(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and os.geteuid() != 0,
        "requires unprivileged Linux x86-64",
    )
    g.require(not re.search(r"[:$\s]", str(output)), "unsafe library path")
    g.require(shutil.disk_usage(output.parent).free >= 20 * 1024**3, "need 20 GiB free")
    available = int(
        re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())[1]
    )
    g.require(available >= 4 * 1024**2, "need at least 4 GiB available host RAM")
    output.mkdir(mode=0o700)
    report = {
        "status": "failed",
        "residency": "unverified: no profiler/copy trace",
        "input_mode": "pinned_direct_tokens",
        "os": platform.platform(),
        "libc": platform.libc_ver(),
        "host_available_kib": available,
        "commit": g.COMMIT,
        "assets": [a._asdict() for a in (*g.RUNTIME, g.MODEL)],
    }
    key = secrets.token_hex(32)
    try:
        driver.probe()
        device = report["device"] = g.gpu()
        g.require(device["free_mib"] >= 14000, "insufficient free T4 memory")
        with tempfile.TemporaryDirectory(dir=output) as root:
            pilot(Path(root), output, device, report, key)
    except Exception as exc:  # noqa: BLE001 - redact all failure paths at CLI boundary
        # Do not persist arbitrary exception text (including signed download URLs).
        report["status"] = "failed"
        report["error"] = type(exc).__name__
        trace = exc.__traceback__
        report["failure_frames"] = []
        while trace:
            code = trace.tb_frame.f_code
            if Path(code.co_filename).name.startswith("ms8_gguf"):
                report["failure_frames"].append([code.co_name, trace.tb_lineno])
            trace = trace.tb_next
        raise SystemExit("pilot failed: " + report["error"]) from None
    finally:
        with (output / "report.json").open("x") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(
                json.dumps(report, indent=2, allow_nan=False).replace(key, "[redacted]")
                + "\n"
            )


# Controller-only checks. Never included in the input or sent to the server.
REGRESSIONS = (
    (
        "bill_pages",
        """def check(candidate):
    assert candidate([]) == 0
    assert candidate([0, 1, 1, 4096, 4097]) == 5
    assert candidate([2**60 + 1]) == 2**48 + 1
""",
    ),
    (
        "live_flags",
        """def check(candidate):
    assert candidate([]) == []
    assert candidate([('x', False), ('b', True), ('a', True), ('b', True)]) == ['b', 'a']
    assert candidate([('a', True), ('b', True), ('a', False), ('a', True)]) == ['b', 'a']
    assert candidate([('x', True), ('x', False), ('x', False)]) == []
""",
    ),
    (
        "retry_at",
        """def check(candidate):
    assert candidate([], 1) == []
    assert candidate([(0, 'a'), (0, 'a'), (0, 'b'), (4, 'a'), (5, 'a'), (5, 'b')], 5) == [0, 2, 4, 5]
    assert candidate([(1, 'k'), (3, 'k'), (4, 'k'), (9, 'k'), (10, 'k')], 2) == [0, 1, 3]
""",
    ),
)


def score(report, assets):
    """Controller only: pass a parsed report and verified WASI asset directory."""
    from scripts.ms8_humaneval import extract
    from scripts.ms8_wasi import grade

    rows = report["turns"]
    g.require(
        report["status"] == "generation_complete_ungraded" and len(rows) == 3,
        "incomplete generation",
    )
    for row, text, ids in zip(rows, PROMPTS, IDS):
        g.require(
            row["user"] == text and row["request"] == payload(ids), "panel mismatch"
        )
        g.validate_completion(row["request"], row["response"])
    return {
        name: grade(
            extract(row["response"]["content"], {"entry_point": name}),
            tests,
            name,
            assets,
        )
        for row, (name, tests) in zip(rows, REGRESSIONS)
    }


if __name__ == "__main__":
    main()
