import hashlib
import json
from pathlib import Path

import pytest

from scripts import ms8_curriculum as c


def answer(case):
    return "\n".join(
        f"```python\n{case.solution[name].rstrip()}\n```" for name in case.files
    )


@pytest.mark.parametrize("arm", c.ARMS)
def test_identity(arm, monkeypatch):
    sha = c.pin(arm)
    original = c.gen.panel
    with c.adapter():
        assert len(c.gen.panel()) == 48
        meta = c.gen.deployment(arm, sha)
        assert meta["step"] == 256 and meta["sha256"] == sha
        assert meta["intervention"] == (
            "target" if arm.startswith("copied") else "lora"
        )
        with pytest.raises(ValueError, match="pin"):
            c.gen.checkpoint(arm, None, "0" * 64)
        source = c.diverse if arm.endswith("wide") else c.repeated
        monkeypatch.setattr(source, "restore", lambda *a: {"step": 512})
        with pytest.raises(ValueError, match="step"):
            c.gen.checkpoint(arm, None, sha)
    assert original is c.gen.panel


def test_reference_stream(tmp_path):
    stock = Path("reports/cognition/COG-EXP-046-stock.json").read_bytes()
    assert (
        hashlib.sha256(stock).hexdigest()
        == "5adc34c4bbc5e886fd94b4248bf646c89cde0aeada92ee2d450dc1a7bf13e93d"
    )
    assert len({c.pin(a) for a in c.ARMS}) == 4
    base = json.loads(stock)
    head = base["header"]
    assert head["prompt_sha256"] == c.INPUTS
    arm = "copied-wide"
    with c.adapter():
        head["deployment"] = c.gen.deployment(arm, c.pin(arm))
    rows = [
        {
            **c.gen._identity(case, style),
            "first": {"text": answer(case), "tokens": 1, "eos": True},
        }
        for case, style in c.holdout.panel()
    ]
    path = tmp_path / "private.jsonl"

    def save():
        path.write_text("\n".join(map(json.dumps, [head, *rows, base["footer"]])))

    save()
    out = c.grade(arm, path)
    assert len(out["both"]) == 24 and len(out["records"]) == 48
    assert "text" not in out["records"][0]["first"]
    with pytest.raises(ValueError, match="metadata"):
        c.grade("copied-repeat", path)
    head["prompt_sha256"] = "0" * 64
    save()
    with pytest.raises(ValueError, match="metadata"):
        c.grade(arm, path)
