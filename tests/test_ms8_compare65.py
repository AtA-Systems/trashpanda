import pytest

from scripts import ms8_compare65 as run


def test_controls_and_repairs():
    refs = run.controls()
    assert [r["matched_panels"]["passed"] for r in refs.values()] == [91, 88, 92]
    for r in refs.values():
        assert len(r["matched_panels"]["maintenance"]) == 48
        assert [x["key"] for x in r["repairs"]] == [k["key"] for k, _ in run.fresh()]
        assert r["inputs"] == refs["stock"]["inputs"]


def test_only_final_scalar():
    audit = run.expected()
    run.check("scalar", audit)
    for arm in ("trained", "stock", "scramble"):
        with pytest.raises(ValueError, match="audit"):
            run.check(arm, audit)
    for key in audit:
        with pytest.raises(ValueError, match="audit"):
            run.check("scalar", {**audit, key: None})


def test_incomplete():
    with pytest.raises(ValueError, match="incomplete"):
        run.grade(b"{}\\n" * 239, "scalar")


def test_drift(monkeypatch):
    monkeypatch.setitem(run.CONTROLS, "trained", "x")
    with pytest.raises(ValueError, match="control drift"):
        run.controls()
