import json
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
from scripts import probe_ms6_s2 as probe

pytestmark = pytest.mark.unit


def test_locked_and_balanced():
    assert (
        probe.panel_hash()
        == "283b84651d354dfd8fb88a4d921aeaf0ef8afe8cef00cda3266e9ffc55b838fe"
    )
    for lang in ("en", "es"):
        for task in probe.TASKS:
            seen = set()
            for test, n in [(False, 64), (True, 36)]:
                rows = probe.panel(lang, task, test)
                assert len(rows) == n * 3
                assert all(sum(r[2] for r in rows[j::3]) == n // 2 for j in range(3))
                ids, pos, marks = probe.pack(rows)
                for i, (text, spans, label) in enumerate(rows):
                    assert text not in seen
                    seen.add(text)
                    assert label == (rows[i - i % 3][2] ^ (i % 3 == 1))
                    for s, m in zip(spans, marks[i], strict=True):
                        if s is None:
                            assert m is None and task == "negation"
                            continue
                        row, start, end = m
                        assert pos[row, start] == s[0]
                        assert (
                            bytes(ids[row, start:end].tolist()).decode()
                            == text.encode()[s[0] : s[1]].decode()
                        )
                position, spelling = probe.controls(rows)
                assert (spelling[::3] == spelling[1::3]).all()
                # He/She and Él/Ella shift the predicate; retain this as a control.
                assert (position[::3] == position[1::3]).all() == (task != "reference")


def test_scored_panel_and_controls():
    receipt = (
        Path(__file__).resolve().parents[1]
        / "reports/cognition/COG-EXP-020S2-probe.json"
    )
    data = json.loads(receipt.read_text())
    assert data["panel_sha256"] == probe.panel_hash()
    for lang in ("en", "es"):
        for task in probe.TASKS:
            cell = data["scores"][lang][task]
            fit = probe.panel(lang, task, False)
            test = probe.panel(lang, task, True)
            rows = fit + test
            y = probe.np.array([r[2] for r in rows])
            assert len(fit) == 3 * cell["fit_families"]
            assert len(test) == 3 * cell["test_families"]
            for name, x in zip(
                ("position", "spelling"), probe.controls(rows), strict=True
            ):
                assert cell[name] == probe.score(x, y, len(fit))
            assert [(r["seed"], r["step"]) for r in cell["starts"]] == [
                (seed, step) for seed in (11, 23, 47) for step in (0, 610)
            ]
            for row in cell["starts"]:
                for name in ("context", "shuffled"):
                    m = row[name]
                    first, flip, stable = m["per_variant"]
                    assert m["items"] == first + flip + stable
                    assert 0 <= m["families"] <= min(m["pairs"], stable)
                    assert m["pairs"] <= min(first, flip)
                    assert max(first, flip, stable) <= cell["test_families"]


def test_complete_family_metric():
    x = probe.np.array([[0], [1], [0], [1], [0], [1]] * 2)
    y = x[:, 0].copy()
    y[-1] = 0
    assert probe.score(x, y, 6) == {
        "items": 5,
        "pairs": 2,
        "families": 1,
        "per_variant": [2, 2, 1],
    }
