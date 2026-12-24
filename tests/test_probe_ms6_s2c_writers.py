import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from scripts import probe_ms6_s2c_writers as w

pytestmark = pytest.mark.unit


def test_prefix_and_utf8_alignment():
    class Echo:
        def __call__(self, x, pos):
            assert x.shape == pos.shape == (1, 512)
            assert x[0, :3].tolist() == [256, 195, 169]
            assert pos[0, -1] == 511
            return torch.zeros(1, 512, 258)

    assert w.logprob(Echo(), "é", "sí") == pytest.approx(
        -5 * torch.log(torch.tensor(258.0)).item()
    )
    with pytest.raises(ValueError):
        w.logits(Echo(), bytes(512))


def test_fixed_word_preference_never_solves_swap(monkeypatch):
    for cases in w.CASES.values():
        assert len(cases) == 8
        for case in cases:
            monkeypatch.setattr(
                w,
                "logprob",
                lambda model, prompt, value, preferred=case[1]: int(value == preferred),
            )
            assert w.contrasts(None, case) == [1, -1, -1, 1]


def test_receipt():
    path = (
        Path(__file__).resolve().parents[1]
        / "reports/cognition/COG-EXP-020S2C-writers.json"
    )
    record = json.loads(path.read_bytes())
    for lang, (step, pin) in w.PINS.items():
        row = record["writers"][lang]
        assert (row["step"], row["sha256"]) == (step, pin)
        assert len(row["margins"]) == 8 and all(len(m) == 4 for m in row["margins"])
        assert len(row["samples"]) == len(w.PROMPTS[lang]) == 3
