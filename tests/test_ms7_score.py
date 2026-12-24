import json
import sys

import pytest

from scripts import ms7_score as score


def synthetic_rows(reader):
    for policy in (
        "bm25",
        "scalar",
        "native",
        "pre11",
        "scratch11",
        "scratch23",
        "direct",
    ):
        conditions = (
            ("direct", "direct_bad")
            if policy == "direct"
            else ("local", "none", "misleading", "absent", "changed")
        )
        for condition in conditions:
            for i in range(90 if condition == "changed" else 0, 96):
                called = condition in ("none", "misleading", "absent", "changed")
                target = "new" if condition == "changed" else "support"
                hits = ["bad", target] if called else []
                selected = "bad" if condition == "direct_bad" else target
                status = "quote"
                span = [3, 4] if condition == "changed" else [1, 2]
                if condition == "absent":
                    hits, selected = ["bad"], None
                    status = (
                        "decline",
                        "empty",
                        "no_answer",
                        "invalid",
                        "error",
                        "quote",
                    )[i % 6]
                    if status == "empty":
                        hits = []
                    if status in ("quote", "no_answer"):
                        selected = "bad"
                if condition == "none":
                    if i == 0:
                        hits.reverse()
                    if i == 1:
                        selected = "bad"
                    if i == 90:
                        span = [0, 1]
                if condition == "changed" and i == 91:
                    span = [1, 2]
                if policy == "bm25" and condition in ("local", "misleading"):
                    status = "no_answer"
                if reader == "densephrases" and condition == "none":
                    status = "no_answer"
                yield {
                    "i": i,
                    "condition": condition,
                    "policy": policy,
                    "called": called,
                    "hits": hits,
                    "selected": selected,
                    "status": status,
                    "span": span if status == "quote" else None,
                    "cached": selected is not None and (i > 1 or policy == "direct"),
                    "route_ms": float(i + 1),
                    "reader_ms": 0.0 if selected is None else 2.0,
                    "extra": "ignored",
                }


@pytest.fixture
def inputs(tmp_path):
    panel = tmp_path / "panel.json"
    cases = [
        {"kind": "name", "ref": "support", "local": "bad", "spans": [[0, 2], [1, 2]]}
        for _ in range(96)
    ]
    for case in cases[90:]:
        case.update(other="new", other_spans=[[3, 4]])
    panel.write_text(json.dumps({"cases": cases}))
    for reader in ("minilm", "densephrases"):
        rows = list(synthetic_rows(reader))
        if reader == "densephrases":
            rows.reverse()
            rows[0].update(route_ms=99.0, cached=False)
        (tmp_path / f"{reader}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    return panel, tmp_path


def test_cli(inputs, monkeypatch):
    panel, out = inputs
    monkeypatch.setattr(sys, "argv", ["scripts.ms7_score", str(panel), str(out)])
    score.main()
    summary = json.loads((out / "summary.json").read_text())
    mini = summary["readers"]["minilm"]
    arm = mini["pre11"]
    groups = arm["conditions"]
    none = groups["none"]
    assert none["quote"] == none["calls"] == none["reader_calls"] == none["top5"] == 96
    assert none["top1"] == none["unsupported_quotes"] == 1
    assert none["selected_gold"] == none["selected_at5"] == 95
    assert none["exact"] == none["exact_at5"] == none["searched_exact"] == 94
    assert none["fresh_reader_calls"] == 2 and groups["local"]["searched_exact"] == 0
    assert none["fresh_ms"] == {"n": 2, "p50": 3.5, "p95": 3.95}
    absent = groups["absent"]
    assert all(absent[s] == 16 for s in score.STATUSES)
    assert absent["reader_calls"] == 32 and absent["fresh_ms"]["n"] == 64
    assert absent["unsupported_quotes"] == 16 and absent["exact"] == 0
    assert groups["changed"]["exact"] == 5 and arm["exact_both_versions"] == 4
    assert arm["all_four"] == 46
    direct = mini["direct"]["conditions"]
    assert direct["direct"]["exact"] == direct["direct_bad"]["unsupported_quotes"] == 96
    assert direct["direct"]["fresh_ms"] == {"n": 0, "p50": None, "p95": None}
    assert arm["vs_bm25"] == {
        "wins": 96,
        "losses": 0,
        "ties": 0,
        "mean_delta": 2,
        "ci95": [2, 2],
    }
    swap = summary["densephrases_vs_minilm"]["pre11"]
    assert (swap["wins"], swap["losses"], swap["ties"]) == (0, 94, 2)
    assert swap["ci95"][0] <= -94 / 96 <= swap["ci95"][1]
    with pytest.raises(FileExistsError):
        score.main()


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "outside", "field", "routing"]
)
def test_reject_bad_trace(inputs, fault):
    panel, out = inputs
    path = out / "densephrases.jsonl"
    lines = path.read_text().splitlines()
    row = json.loads(lines.pop())
    if fault == "duplicate":
        lines.append(lines[0])
    elif fault != "missing":
        if fault == "outside":
            row["condition"] = "changed"
        elif fault == "field":
            del row["cached"]
        else:
            row["selected"] = "bad"
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines))
    with pytest.raises(
        ValueError, match="routing" if fault == "routing" else "missing"
    ):
        score.summarize(panel, out)


def test_revision_required(inputs):
    panel, out = inputs
    data = json.loads(panel.read_text())
    del data["cases"][90]["other_spans"]
    panel.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="revision 90"):
        score.summarize(panel, out)
