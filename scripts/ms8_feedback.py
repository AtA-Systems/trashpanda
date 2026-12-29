"""Single-process 044 replay: prepare on controller, generate on T4, grade in WASI."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import ms8_dosegen as gen

PINS = {
    "stock": "35e83e599c4f1f97bba8fb9b4506fb140bb51b552cf32893d1becc493d9de9f0",
    "copied64": "8a74b3f4f1a4117b504b899ce792221853095a056df5a6859141af90d7b4e08c",
}
MODES = ("blind", "informed")


def parent(arm):
    raw = Path(f"reports/cognition/COG-EXP-043-{arm}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[arm]:
        raise ValueError("parent digest")
    return json.loads(raw)


def prepare(arm, source):
    old = parent(arm)
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != old["private_sha256"]:
        raise ValueError("first stream")
    return [
        json.loads(line)["first"]["text"]
        for line, r in zip(data.splitlines()[1:-1], old["records"], strict=True)
        if r["first"]["public"] != "pass"
    ]


def prompts(arm, mode, answers):
    if mode not in MODES:
        raise ValueError("mode")
    tasks = {}
    replies = iter(answers)
    for (c, s), r in zip(gen.panel(), parent(arm)["records"], strict=True):
        a = r["first"]
        if gen._identity(c, s) != {k: v for k, v in r.items() if k != "first"}:
            raise ValueError("panel")
        if a["public"] == "pass":
            continue
        text = next(replies, None)
        if not isinstance(text, str) or gen.repair.digest(text) != a["sha256"]:
            raise ValueError("first answer")
        lead = ""
        if mode == "informed":
            lead = f"The public check failed ({a['public']}). Public check:\n```python\n{c.public.rstrip()}\n```\n"
        request = (
            lead
            + "Review your previous answer against every requirement. Return both corrected modules in the original order as two fenced Python code blocks, without explanation."
        )
        tasks[c.key, s] = gen.repair.messages(c, s) + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": request},
        ]
    if len(tasks) != len(answers):
        raise ValueError("answer count")
    return tasks


@contextmanager
def revision(arm, mode, answers):
    tasks = prompts(arm, mode, answers)
    pairs = [(c, s) for c, s in gen.panel() if (c.key, s) in tasks]

    def messages(c, s):
        return tasks[c.key, s]

    def identity(c, s):
        return {
            "key": c.key,
            "style": s,
            "prompt_sha": gen.repair.digest(json.dumps(messages(c, s), sort_keys=True)),
        }

    with (
        patch.object(gen, "panel", return_value=pairs),
        patch.object(gen.repair, "messages", messages),
        patch.object(gen, "_identity", identity),
    ):
        yield


def receipt(arm, mode, source, path):
    old = parent(arm)
    with revision(arm, mode, prepare(arm, source)):
        out = gen.receipt(path, arm, old["header"]["deployment"]["sha256"])
    updates = {(r["key"], r["style"]): r["first"] for r in out.pop("records")}
    for row in old["records"]:
        row["revision"] = updates.get((row["key"], row["style"]))
    out["records"] = old["records"]
    passed = {r["key"] for r in out["records"]}
    for r in out["records"]:
        if (r["revision"] or r["first"])["full"] != "pass":
            passed.discard(r["key"])
    out.update(
        both=sorted(passed),
        policy=mode,
        parent_sha256=PINS[arm],
        private_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "generate", "grade"])
    p.add_argument("arm", choices=PINS)
    p.add_argument("mode", choices=MODES)
    p.add_argument("source", type=Path)
    p.add_argument("extra", nargs="?", type=Path)
    a = p.parse_args()
    if a.action == "generate":
        with revision(a.arm, a.mode, json.loads(a.source.read_bytes())):
            gen.run(a.arm, a.extra, parent(a.arm)["header"]["deployment"]["sha256"])
        return
    if a.action == "prepare":
        result = prepare(a.arm, a.source)
    else:
        result = receipt(a.arm, a.mode, a.source, a.extra)
        if result != receipt(a.arm, a.mode, a.source, a.extra):
            raise ValueError("regrade mismatch")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
