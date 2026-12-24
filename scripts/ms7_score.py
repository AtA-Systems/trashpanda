"""Offline MS7 scoring: python -m scripts.ms7_score PANEL OUTDIR.

readers[reader][policy].conditions contains counts (not rates). top1/top5
count searched rows with support; selected_at5 and exact_at5 use top5 as
denominator. searched_exact uses calls as denominator. reader_calls counts
logical selections; fresh_reader_calls and fresh_ms exclude cache hits.
Paired differences
are candidate minus baseline in correct views per question (0–4 per arm).
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

READERS = ("minilm", "densephrases")
POLICIES = ("bm25", "scalar", "native", "pre11", "scratch11", "scratch23")
MAIN = ("local", "none", "misleading", "absent")
STATUSES = ("quote", "no_answer", "decline", "empty", "invalid", "error")
N = 96
CHANGED = range(90, N)
VIEWS = {p: (*MAIN, "changed") for p in POLICIES} | {"direct": ("direct", "direct_bad")}


def indices(condition):
    return CHANGED if condition == "changed" else range(N)


def ref(value):
    return isinstance(value, str) and bool(value)


def span(value):
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(x) is int for x in value)
        and 0 <= value[0] < value[1]
    )


def ranges(values):
    return isinstance(values, list) and bool(values) and all(map(span, values))


def load_panel(path):
    cases = json.loads(path.read_text())["cases"]
    if not isinstance(cases, list) or len(cases) != N:
        raise ValueError("expected 96 cases")
    for i, case in enumerate(cases):
        if not (
            isinstance(case, dict)
            and all(ref(case.get(k)) for k in ("kind", "ref", "local"))
            and ranges(case.get("spans"))
            and case["ref"] != case["local"]
        ):
            raise ValueError(f"invalid case {i}")
        if i in CHANGED:
            if not (
                ref(case.get("other"))
                and case["other"] != case["ref"]
                and ranges(case.get("other_spans"))
            ):
                raise ValueError(f"invalid revision {i}")
        elif "other" in case or "other_spans" in case:
            raise ValueError(f"unexpected revision {i}")
    return cases


def load_rows(path):
    missing = {(p, c, i) for p in VIEWS for c in VIEWS[p] for i in indices(c)}
    rows = {}
    with path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            try:
                key = row["policy"], row["condition"], row["i"]
                missing.remove(key)
                hits, selected = row["hits"], row["selected"]
                valid = (
                    type(row["i"]) is int
                    and type(row["called"]) is bool
                    and type(row["cached"]) is bool
                    and row["status"] in STATUSES
                    and isinstance(hits, list)
                    and all(map(ref, hits))
                    and (selected is None or ref(selected))
                    and (row["span"] is None or span(row["span"]))
                    and (
                        row["status"] != "quote"
                        or (selected and row["span"] is not None)
                    )
                    and all(
                        type(t) in (float, int) and math.isfinite(t) and t >= 0
                        for t in (row["route_ms"], row["reader_ms"])
                    )
                )
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    f"{path}:{line_no}: missing, duplicate or unexpected key"
                ) from exc
            if not valid:
                raise ValueError(f"{path}:{line_no}: invalid trace")
            rows[key] = row
    if missing:
        raise ValueError(
            f"{path}: missing {len(missing)} rows, including {min(missing)}"
        )
    return rows


def score_group(cases, rows, policy, condition):
    counts = Counter(dict.fromkeys(STATUSES, 0))
    times, solved = [], []
    for i in indices(condition):
        case, row = cases[i], rows[policy, condition, i]
        gold, admissible = case["ref"], case["spans"]
        if condition == "changed":
            gold, admissible = case["other"], case["other_spans"]
        elif condition in ("absent", "direct_bad"):
            gold = None
        status = row["status"]
        selected = gold is not None and row["selected"] == gold
        exact = selected and status == "quote" and row["span"] in admissible
        hits = row["hits"] if row["called"] else []
        available = gold in hits[:5]
        counts[status] += 1
        counts.update(
            n=1,
            exact=exact,
            selected_gold=selected,
            unsupported_quotes=status == "quote" and not selected,
            calls=row["called"],
            searched_exact=row["called"] and exact,
            reader_calls=row["selected"] is not None,
            fresh_reader_calls=row["selected"] is not None and not row["cached"],
            top1=gold in hits[:1],
            top5=available,
            selected_at5=available and selected,
            exact_at5=available and exact,
        )
        solved.append(exact if gold else status in ("no_answer", "decline", "empty"))
        if not row["cached"]:
            times.append(row["route_ms"] + row["reader_ms"])
    p50, p95 = np.percentile(times, [50, 95]).tolist() if times else (None, None)
    return {**counts, "fresh_ms": {"n": len(times), "p50": p50, "p95": p95}}, np.array(
        solved
    )


def paired(candidate, baseline, draws):
    delta = candidate - baseline
    return {
        "wins": int(sum(delta > 0)),
        "losses": int(sum(delta < 0)),
        "ties": int(sum(delta == 0)),
        "mean_delta": float(delta.mean()),
        "ci95": np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist(),
    }


def summarize(panel, outdir):
    cases = load_panel(panel)
    traces = {r: load_rows(outdir / f"{r}.jsonl") for r in READERS}
    for key, first in traces["minilm"].items():
        second = traces["densephrases"][key]
        if any(first[k] != second[k] for k in ("called", "hits", "selected")):
            raise ValueError(f"reader routing mismatch: {key}")

    draws = np.random.default_rng(11).integers(N, size=(10000, N))
    readers, scores = {}, {}
    for reader, rows in traces.items():
        readers[reader] = {}
        for policy, conditions in VIEWS.items():
            groups, solved = {}, {}
            for c in conditions:
                groups[c], solved[c] = score_group(cases, rows, policy, c)
            result = readers[reader][policy] = {"conditions": groups}
            if policy == "direct":
                continue
            totals = scores[reader, policy] = np.sum([solved[c] for c in MAIN], axis=0)
            result["all_four"] = int(sum(totals == 4))
            result["exact_both_versions"] = int(
                sum(solved["none"][CHANGED] & solved["changed"])
            )
            if policy != "bm25":
                result["vs_bm25"] = paired(totals, scores[reader, "bm25"], draws)
    swaps = {
        p: paired(scores["densephrases", p], scores["minilm", p], draws)
        for p in POLICIES
    }
    return {
        "readers": readers,
        "densephrases_vs_minilm": swaps,
        "bootstrap": {
            "seed": 11,
            "draws": len(draws),
            "unit": "correct views per question",
            "interval": "percentile 95%",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    summary = summarize(args.panel, args.outdir)
    with (args.outdir / "summary.json").open("x") as stream:
        json.dump(summary, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
