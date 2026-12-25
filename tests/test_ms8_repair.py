import json

import pytest

from scripts import ms8_repair as r

pytestmark = pytest.mark.unit


def test_pair_no_hidden_feedback():
    assert len(r.panel()) == 24
    for case, style in r.panel():
        prompt = r.request(case, style)
        assert case.hidden.strip() not in prompt and case.public in prompt
        assert getattr(case, style) in prompt
        turns = r.messages(case, style, {"public": "assertion", "text": "draft"})
        assert case.hidden.strip() not in turns[-1]["content"]
        with pytest.raises(ValueError):
            r.messages(case, style, {"public": "pass", "text": "draft"})
        answer = "\n".join(
            f"```python\n{src}```" if src.endswith("\n") else f"```python\n{src}\n```"
            for src in case.solution.values()
        )
        assert [s.strip() for s in r.parse(case, answer).values()] == [
            s.strip() for s in case.solution.values()
        ]
        assert r.parse(case, answer + "\n```python\npass\n```") is None
        assert r.parse(case, "<think>" + answer) is None


def test_ledger(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        r, "verdict", lambda c, t, hidden=False: "pass" if t == "fixed" else "assertion"
    )
    records = [
        {
            "arm": "C7",
            "seed": 42,
            "gpu": "Tesla T4",
            "torch": "v",
            "transformers": "v",
            "cuda": "v",
            "load_s": 1,
        }
    ]
    for case, style in r.panel():
        records.append(
            {
                "key": case.key,
                "style": style,
                "prompt_sha": r.digest(r.request(case, style)),
                "first": {
                    "text": "bug",
                    "tokens": 4,
                    "eos": True,
                    "public": "assertion",
                },
                "repair": {"text": "fixed", "tokens": 5, "eos": True},
            }
        )
    records.append({"peak_bytes": 2, "elapsed_s": 1})
    p = tmp_path / "receipt"
    p.write_text("\n".join(map(json.dumps, records)))
    r.process(p, True)
    text = capsys.readouterr().out
    assert "fixed" not in text and '"text"' not in text
    p.write_text(text)
    r.process(p, False)
    assert json.loads(capsys.readouterr().out)["counts"]["negative"]["final"] == 12
    records[1]["repair"] = None
    p.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError):
        r.process(p, True)


def test_discordance_distinguishes_recovery_from_first_pass():
    passed = {"full": "pass"}
    failed = {"full": "assertion"}
    rows = [
        {"first": a, "repair": b}
        for a, b in [(passed, None), (failed, passed), (failed, None), (passed, None)]
    ]
    assert r.discordance(rows, False) == {"plain_only": 1, "negative_only": 1}
    assert r.discordance(rows, True) == {"both": 1, "negative_only": 1}
