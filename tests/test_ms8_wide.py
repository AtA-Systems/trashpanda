import pytest

from scripts import ms8_cases, ms8_dosecases, ms8_fresh, ms8_holdout
from scripts import ms8_wide as w


def test_panel():
    pool = w.cases()
    assert len(pool) == len({c.key for c in pool}) == 96
    other = (
        *w.ms8_traincases.cases(),
        *ms8_dosecases.cases(),
        *ms8_fresh.cases(),
        *ms8_cases.cases(),
        *(c for c, s in ms8_holdout.panel() if s == "plain"),
    )
    assert not {c.key for c in pool}.intersection(c.key for c in other)
    assert not {q for q, a in w.pairs()}.intersection(
        w.request(c, s) for c in other for s in ("plain", "negative")
    )
    assert (
        w.plan("copied")["order_sha"]
        == w.plan("lora")["order_sha"]
        == "c0fa1783bf29068aa548650608299158469171abe13d83162d36d549e23a4877"
    )
    assert w.plan("copied")["parent_arm"] == "target"
    with pytest.raises(ValueError):
        w.plan("random")


@pytest.mark.parametrize("c", w.cases(), ids=lambda c: c.key)
def test_cases(c):
    from dataclasses import replace

    from scripts.ms8_repair import verdict

    def grade(files, hidden=True):
        return verdict(c, w.ms8_traincases.answer(replace(c, solution=files)), hidden)

    assert grade(c.files, False) == "assertion"
    assert grade(c.solution) == "pass"
    for k in c.files:
        assert grade({**c.files, k: c.solution[k]}) not in ("pass", "format")


@pytest.mark.parametrize("arm", w.PINS)
def test_restore(monkeypatch, arm):
    from types import SimpleNamespace

    shapes = w.dose._shapes(arm)
    vals = {k: SimpleNamespace(shape=v) for k, v in shapes.items()}
    group = {
        "params": list(range(len(vals))),
        "weight_decay": 0.01,
        "foreach": False,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
    }
    opt = {
        "param_groups": [group],
        "state": {i: {"exp_avg": v} for i, v in enumerate(vals.values())},
    }
    state = {
        "step": 128,
        "optimizer": opt,
        "train": vals,
        "diagnostics": {
            k: {p: [1.0] * n for p, n in w.dose.SIZES.items()}
            for k in ("stock", "initial", 64, 128)
        },
        "lengths": [(80, 40)] * 64,
    }
    monkeypatch.setattr(w.specialize, "restore", lambda *a: state)
    spec = w.plan(arm)
    assert w.restore(None, None, spec) == state
    state["lengths"].pop()
    with pytest.raises(ValueError, match="lengths"):
        w.restore(None, None, spec)
    with pytest.raises(ValueError, match="plan"):
        w.restore(None, None, {**spec, "steps": 512})
