import json

import pytest

from scripts import ms8_baseline58 as b


def stream():
    return [
        {
            "plan": b.plan(),
            "gpu": "Tesla T4",
            "torch": "2.14.1+cu130",
            "cuda": "13.0",
            "transformers": "4.57.6",
            "load_s": 1,
        },
        *[{"id": i, "text": "private text", "tokens": [42, b.EOS]} for i in range(120)],
        {"seconds": 10, "peak": 2000},
    ]


def raw(rows):
    return b"\n".join(map(b.encode, rows)) + b"\n"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (" x ", "x"),
        ("Explanation\n```python\nx\n```", "x"),
        ("```\nx\n```\n```\ny\n```", ""),
        ("```py\nfoo", ""),
        ("```js\nfoo\n```", ""),
    ],
)
def test_extract(text, expected):
    assert b.extract(text) == expected


@pytest.mark.parametrize(
    ("index", "key", "value"),
    [
        (0, "gpu", "CPU"),
        (0, "plan", {}),
        (1, "tokens", [1]),
        (2, "tokens", [b.EOS, 3, b.EOS]),
        (3, "id", 7),
        (4, "tokens", [False, b.EOS]),
        (-1, "seconds", 0),
    ],
)
def test_reject(index, key, value):
    rows = stream()
    rows[index][key] = value
    with pytest.raises(ValueError):
        b.validate(raw(rows), list(range(120)))


def test_cap_and_truncation():
    rows = stream()
    rows[2]["tokens"] = [2] * 512
    assert len(b.validate(raw(rows), list(range(120)))[1]) == 120
    with pytest.raises(ValueError):
        b.validate(raw(rows[:-1]), list(range(120)))


def test_sanitized(monkeypatch):
    rows = [{"task_id": i} for i in range(120)]
    monkeypatch.setattr(b.mbpp, "items", lambda split: rows if split == "train" else [])
    monkeypatch.setattr(b.mbpp, "prompt", lambda row: "question")
    monkeypatch.setattr(
        b, "PROMPTS", b.sha(b.encode([[i, "question"] for i in range(120)]))
    )
    results = iter(["pass"] * 240 + ["pass", "syntax"])
    monkeypatch.setattr(b.mbpp, "grade", lambda *args: next(results))
    data = raw(stream())
    result = b.grade(data)
    assert result["passed"] == 120 and "private text" not in json.dumps(result)
    with pytest.raises(ValueError, match="unstable"):
        b.grade(data)
