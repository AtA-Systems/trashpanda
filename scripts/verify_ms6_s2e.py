"""Build or verify the S2E receipt without model weights or another training run."""

import argparse
import json
import math
from pathlib import Path

from scripts import ms6_s2e as s

RECEIPT = s.PINS.with_name("COG-EXP-020S2E.json")


def check(ok):
    if not ok:
        raise ValueError("S2E receipt mismatch")


def read(path):
    return json.loads(path.read_bytes())


def count(pred, lang, native=False):
    gold = s.labels(lang)
    check(len(pred) == len(gold) and set(pred) <= set("0123" if native else "012"))
    scores = {
        k: [] for k in ("contrast", "complete", "items", "abstain", "retained", "pair")
    }
    for t in range(len(s.TASKS)):
        start = t * s.TEST * 10
        rows = [
            [pred[j] == gold[j] for j in range(i, i + 10)]
            for i in range(start, start + s.TEST * 10, 10)
        ]
        for key, ids in [
            ("contrast", range(6)),
            ("complete", range(10)),
            ("pair", range(4)),
        ]:
            scores[key].append(sum(all(r[j] for j in ids) for r in rows))
        for key, ids in [
            ("items", range(10)),
            ("abstain", (6, 9)),
            ("retained", (7, 8)),
        ]:
            scores[key].append(sum(r[j] for r in rows for j in ids))
    return scores


def collect(root):
    result = {
        "cache": {},
        "fits": [],
        "start": int((root / "start").read_text()),
        "end": int((root / "end").read_text()),
    }
    for lang in s.LANGS:
        d = read(root / f"{lang}.json")
        check(s.digest(root / f"{lang}.pt") == d["cache"])
        d["metrics"] = count(s.native_labels(lang, d["native"]), lang, True)
        result["cache"][lang] = d
        for arm in s.ARMS:
            for seed in s.SEEDS:
                r = read(root / f"{lang}-{arm}-{seed}.json")
                check((r["fit"], r["arm"], r["seed"]) == (lang, arm, seed))
                for target, x in r["scores"].items():
                    x["metrics"] = count(x["pred"], target)
                result["fits"].append(r)
    return result


def verify(result):
    check(0 < result["end"] - result["start"] <= 7200)
    stats = {}
    for lang in s.LANGS:
        d = result["cache"][lang]
        check(d["panel"] == s.panel_hash(lang))
        for (text, _, _, _), (answer, margin) in zip(
            list(s.panel(lang))[s.FIT * 10 * len(s.TASKS) :], d["native"], strict=True
        ):
            check(answer and answer in text and math.isfinite(margin))
        check(count(s.native_labels(lang, d["native"]), lang, True) == d["metrics"])
        stats["native-" + lang] = [d["metrics"]]
    expected = {(a, b, c) for a in s.LANGS for b in s.ARMS for c in s.SEEDS}
    for r in result["fits"]:
        fit, arm, seed = r["fit"], r["arm"], r["seed"]
        expected.remove((fit, arm, seed))
        check(len(r["losses"]) == 16 and all(map(math.isfinite, r["losses"])))
        check(set(r["scores"]) == ({"en", "es"} if fit == "en" else {"es"}))
        for target, x in r["scores"].items():
            key = f"{fit}-{target}-{arm}"
            check(count(x["pred"], target) == x["metrics"])
            stats.setdefault(key, []).append(x["metrics"])
            check(len(x.get("shuffle", [])) == (0 if arm == "question" else 10))
            if arm != "question":
                stats.setdefault(key + "-shuffle", []).extend(
                    count(p, target) for p in x["shuffle"]
                )
    check(not expected)
    summary = {}
    for key, records in stats.items():
        totals = {
            k: [sum(v) for v in zip(*(r[k] for r in records), strict=True)]
            for k in records[0]
        }
        summary[key] = {
            "runs": len(records),
            "totals": totals,
            "contrast_counts": [sum(r["contrast"]) for r in records],
        }
    decisions = {}
    for lang in s.LANGS:
        prefix = f"{lang}-{lang}-"
        full, mean, control, shuffle = [
            summary[prefix + k]["totals"]
            for k in ("full", "mean", "question", "full-shuffle")
        ]
        n = s.TEST * len(s.TASKS) * len(s.SEEDS)
        decisions[lang] = {
            "task_controls": [
                a > b and a * 10 > c
                for a, b, c in zip(
                    full["contrast"],
                    control["contrast"],
                    shuffle["contrast"],
                    strict=True,
                )
            ],
            "gap": 10 * (sum(full["contrast"]) - sum(mean["contrast"])) >= n,
            "abstain": sum(full["abstain"]) > n,
            "retained": sum(full["retained"]) > n,
        }
    return summary, decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--receipt", type=Path, default=RECEIPT)
    args = p.parse_args()
    data = collect(args.collect) if args.collect else read(args.receipt)
    table, checks = verify(data)
    if args.collect:
        s.save(args.receipt, data)
    for key, row in table.items():
        print(
            key,
            row["runs"],
            {k: sum(v) for k, v in row["totals"].items()},
            row["totals"]["contrast"],
            min(row["contrast_counts"]),
            max(row["contrast_counts"]),
        )
    print(checks)
