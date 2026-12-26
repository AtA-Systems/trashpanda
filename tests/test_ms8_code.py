import json

import pytest

from scripts import ms8_code as c

pytestmark = pytest.mark.unit


def test_private_generation_boundary(tmp_path, monkeypatch, capsys):
    rows = [
        {"task_id": f"HumanEval/{n}", "entry_point": "f", "test": "test"}
        for n in range(164)
    ]
    source = "def f(): return 982345"
    h = {
        "arm": "III",
        "gpu": "Tesla T4",
        "seed": 42,
        "inputs": "a" * 64,
        "dataset": c.SHA,
    }
    records = [
        h,
        *[
            {"task_id": r["task_id"], "text": source, "tokens": 16, "eos": True}
            for r in rows
        ],
        {"inference_s": 9, "peak_bytes": 1},
    ]
    path = tmp_path / "private"
    path.write_text("\n".join(map(json.dumps, records)))
    monkeypatch.setattr(c, "grade", lambda *_: "pass")
    c.sanitize(path, rows, tmp_path)
    text = capsys.readouterr().out
    assert source not in text and c.digest(source) in text
    public = tmp_path / "public"
    public.write_text(text)
    assert c.score(public, rows)[0]["correct"] == 164
    with pytest.raises(ValueError):
        c.score(path, rows)
    lines = text.splitlines()
    del lines[1]
    public.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        c.score(public, rows)


def test_scratchpad_is_not_an_answer():
    draft = "<think>\n```python\ndef f(): return 0\n```\n"
    assert c.extract(draft, {}) == ""
    final = "def f(): return 1"
    assert c.extract(draft + "</think>\n" + final, {}) == final
