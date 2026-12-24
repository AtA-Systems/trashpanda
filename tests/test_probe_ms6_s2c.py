import json
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")
from scripts import probe_ms6_s2c as replay

pytestmark = pytest.mark.unit


def test_pinned_result_and_same_seed_comparison():
    root = Path(__file__).resolve().parents[1]
    prior = json.loads((root / replay.BASELINE).read_bytes())
    result = json.loads(
        (root / "reports/cognition/COG-EXP-020S2C-probe.json").read_bytes()
    )
    assert result["panel_sha256"] == prior["panel_sha256"] == replay.probe.panel_hash()
    assert result["sha256"] == replay.PIN
    assert (result["key"], result["step"]) == ("reader-en-23-fresh", 8485)
    totals = {0: 0, 610: 0, 8485: 0}
    for task in replay.probe.TASKS:
        old = prior["scores"]["en"][task]
        for row in old["starts"]:
            if row["seed"] == 23:
                totals[row["step"]] += row["context"]["families"]
        current = result["scores"][task]
        for group in ("context", "shuffled"):
            s = current[group]
            assert sum(s["per_variant"]) == s["items"]
            assert 0 <= s["families"] <= s["pairs"] <= min(s["per_variant"][:2]) <= 36
        totals[8485] += current["context"]["families"]
    assert totals == {0: 33, 610: 19, 8485: 32}


def test_wrong_checkpoint_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    path = tmp_path / "incorrect.pt"
    path.write_bytes(b"wrong state")
    with pytest.raises(ValueError, match="digest"):
        replay.evaluate(path)
