"""COG-EXP-040: one 24-request panel per server, first answers only.

Controller: prepare(tokenizer_json, new_panel) -> SHA256. Transfer only that
private panel and ms8_gguf{,_code,_driver,_he,_maintenance}.py to the VM.
VM: python3 -I scripts/ms8_gguf_maintenance.py --panel FILE --sha256 SHA --run NEW
Controller: score(run_dir, tokenizer_json) with verified ms8_repair.ASSETS.
For a separate 033 run use fresh=True on both controller calls and new paths.
"""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from . import ms8_gguf_he as he
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ms8_gguf_he as he

g = he.g
N = 24
CAP = 1024
# Canonical public requests, ordered key/style IDs and 037 direct token IDs.
# The VM can reject extra fields, mixed panels or altered prompts without cases.
PINS = {
    "030/031": "8afcfb6cc6f8c5a7bc7e87d97704df7e3ccefdd004c4c64b020d4f51b8e792db",
    "033": "66e4b508bbdc910c2756dc502d099fca9ebeda5892dc6431cdf424d98ffd8f33",
}


def validate(panel):
    g.require(he.digest(he.encode(panel)) in PINS.values(), "unknown maintenance panel")
    g.require(
        len(panel) == N and all(8 < len(t["ids"]) <= 2048 - CAP for t in panel),
        "panel size or context budget",
    )
    return panel


def reference(tokenizer_json, *, fresh=False):
    import tokenizers

    from . import ms8_repair as repair
    from . import ms8_transfer14

    raw = Path(tokenizer_json).read_bytes()
    g.require(
        tokenizers.__version__ == "0.22.2" and he.digest(raw) == he.TOKENIZER_SHA,
        "reference tokenizer pin",
    )
    tokenizer = tokenizers.Tokenizer.from_str(raw.decode())

    def direct(text):
        return tokenizer.encode(he.code.render(text), add_special_tokens=False).ids

    g.require(direct(g.SMOKE) == list(g.DIRECT_IDS), "037 smoke mismatch")
    rows = ms8_transfer14.panel() if fresh else repair.panel()
    panel = []
    for case, style in rows:
        text = repair.request(case, style)
        panel.append(
            {"task_id": f"{case.key}/{style}", "text": text, "ids": direct(text)}
        )
    name = "033" if fresh else "030/031"
    g.require(he.digest(he.encode(panel)) == PINS[name], "maintenance reference drift")
    return name, rows, validate(panel)


def prepare(tokenizer_json, new_panel, *, fresh=False):
    _, _, panel = reference(tokenizer_json, fresh=fresh)
    data = he.encode(panel)
    he.save(Path(new_panel), data)
    return he.digest(data)


def adapter():
    # Private 039 globals bind its CLI, preflight, incremental writer and log
    # guard together. Never patch the imported runner or slice the first trace.
    spec = importlib.util.spec_from_file_location(he.__name__ + "_040", he.__file__)
    vm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vm)
    vm.N, vm.CAP = N, CAP
    vm.validate = validate
    vm.first_trace = g.scheduler
    lifecycle = vm.lifecycle

    def single_server(panel, output):
        runner = lifecycle(panel, output)
        runner.TIMEOUT = 4800  # 1023 decode intervals at 0.25/s plus prefill
        return runner

    vm.lifecycle = single_server
    return vm


def answers(root, panel):
    """Verify the complete archive and ordered requests before any grading."""
    report = json.loads((root / "report.json").read_bytes())
    g.require(
        report["status"] == "generation_complete_ungraded"
        and len(report["record_sha256"]) == N,
        "incomplete run",
    )
    g.require(report["panel_sha256"] == he.digest(he.encode(panel)), "panel digest")
    log = (root / "server.log").read_bytes()
    g.require(
        len(log) < he.LOG_LIMIT and he.digest(log) == report["log_sha256"],
        "log budget or digest",
    )
    full = log.decode(errors="replace")
    g.require(g.placement(full) == report["storage"], "placement mismatch")
    g.require(list(g.assignments(full)) == report["full_splits_nodes"], "assignments")
    replies = []
    end = 0
    for i, task in enumerate(panel):
        data = (root / f"{i:03}.json").read_bytes()
        g.require(he.digest(data) == report["record_sha256"][i], "record digest")
        record = json.loads(data)
        body = dict(he.code.payload(task["ids"]), n_predict=CAP)
        g.require(
            record["task_id"] == task["task_id"]
            and he.encode(record["request"]) == he.encode(body),
            "request mismatch",
        )
        g.validate_completion(body, record["response"])
        offset = record["log_offset"]
        g.require(end <= offset <= record["log_end"] <= len(log), "log offsets")
        end = record["log_end"]
        if i == 0:
            trace = g.scheduler(
                log[:end].decode(errors="replace"),
                log[offset:end].decode(errors="replace"),
            )
            g.require(trace == report["first_scheduler"], "first scheduler mismatch")
        replies.append(record["response"])
    return replies


def score(run_dir, tokenizer_json, *, fresh=False):
    from . import ms8_repair as repair

    name, rows, panel = reference(tokenizer_json, fresh=fresh)
    replies = answers(Path(run_dir), panel)
    verdicts = []
    for (case, style), response in zip(rows, replies, strict=True):
        text = response["content"]
        # verdict parses both modules with repair.parse and grades only in WASI.
        public = repair.verdict(case, text)
        full = repair.verdict(case, text, hidden=True) if public == "pass" else public
        allowed = ("pass", "assertion", "syntax", "runtime", "timeout")
        g.require(
            public in (*allowed, "format") and (public != "pass" or full in allowed),
            "invalid verdict",
        )
        verdicts.append(
            {
                "key": case.key,
                "style": style,
                "public": public,
                "full": full,
                "capped": response["stop_type"] == "limit",
            }
        )

    def summary(items):
        return {
            "n": len(items),
            "capped": sum(r["capped"] for r in items),
            "hidden_failure": sum(
                r["public"] == "pass" and r["full"] != "pass" for r in items
            ),
            **{
                stage: dict(Counter(r[stage] for r in items))
                for stage in ("public", "full")
            },
        }

    return {
        "panel": name,
        **summary(verdicts),
        "by_style": {
            s: summary([r for r in verdicts if r["style"] == s])
            for s in ("plain", "negative")
        },
        "verdicts": verdicts,
    }


if __name__ == "__main__":
    adapter().main()
