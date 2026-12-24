"""Recount paired MS7 outcomes from compact public traces, without weights or new predictions."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from scripts.ms7_score import POLICIES, READERS, summarize

BASE = Path(__file__).resolve().parents[1] / "reports/cognition"
PANEL = BASE / "COG-EXP-021-panel.json"
TRACES = BASE / "COG-EXP-021-traces.jsonl"
REPORT = BASE / "COG-EXP-021-assessment.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(panel, stream, out):
    refs = list(panel["sources"])
    seen = {}
    quotes = 0

    def ref(i):
        if type(i) != int or not 0 <= i < len(refs):
            raise ValueError("bad passage")
        return refs[i]

    for line in stream:
        i, condition, policy, called, ids, pick, route_ms, *responses = json.loads(line)
        case = panel["cases"][i]
        hits = list(map(ref, ids))
        selected = None if pick is None else ref(pick)
        local = {
            "local": case["ref"],
            "misleading": case["local"],
            "direct": case["ref"],
            "direct_bad": case["local"],
        }.get(condition)
        if called:
            if (
                not 0 < len(hits) <= 5
                or len(set(hits)) != len(hits)
                or (selected and selected not in hits)
            ):
                raise ValueError("invalid hits")
            store = condition if condition in ("changed", "absent") else "base"
            if seen.setdefault((i, store), hits) != hits:
                raise ValueError("search drift")
            if store != "base" and case["ref"] in hits:
                raise ValueError("removed support")
            if not set(hits) <= set(
                panel["order"] + ([case["other"]] if store == "changed" else [])
            ):
                raise ValueError("out of store")
        elif hits or not local or selected != local:
            raise ValueError("local read")
        if policy == "bm25" and (not called or selected != hits[0]):
            raise ValueError("baseline")
        for reader, (status, span, cached, reader_ms) in zip(
            READERS, responses, strict=True
        ):
            if (status == "quote") != (span is not None) or (selected is None) != (
                status == "decline"
            ):
                raise ValueError("result type")
            if span:
                if not 0 <= span[0] < span[1] <= panel["sources"][selected]["length"]:
                    raise ValueError("range")
                quotes += 1
            print(
                json.dumps(
                    {
                        "i": i,
                        "condition": condition,
                        "policy": policy,
                        "called": called,
                        "hits": hits,
                        "selected": selected,
                        "route_ms": route_ms,
                        "status": status,
                        "span": span,
                        "cached": cached,
                        "reader_ms": reader_ms,
                    }
                ),
                file=out[reader],
            )
    return quotes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = json.loads(REPORT.read_bytes())
    panel = json.loads(PANEL.read_bytes())
    if sha(TRACES) != report["trace_sha256"] or sha(PANEL) != report["panel_sha256"]:
        raise ValueError("input digest")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with (
            TRACES.open() as stream,
            (root / "minilm.jsonl").open("x") as a,
            (root / "densephrases.jsonl").open("x") as b,
        ):
            quotes = unpack(panel, stream, {"minilm": a, "densephrases": b})
        result = summarize(PANEL, root)
        if result != report["summary"] or quotes != report["quotes"]:
            raise ValueError("outcome mismatch")
        print(
            len(POLICIES),
            "policies plus direct controls;",
            quotes,
            "quote ranges and summary verified",
        )


if __name__ == "__main__":
    main()
