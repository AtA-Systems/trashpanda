import json
import os

import pytest

from scripts import ms8_small as s


def stream(items):
    records = [
        {
            "plan": s.spec("fp32"),
            "gpu": "Tesla T4",
            "torch": "test",
            "cuda": "test",
            "transformers": "4.57.6",
            "bnb": "0.49.2",
            "load_s": 1.0,
            "resident": 10,
            "load_peak": 20,
        }
    ]
    groups = s.panels(items)
    refs = [
        [
            "```python\n" + r["prompt"] + r["canonical_solution"] + "\n```"
            for r in items
        ],
        [
            "\n".join(
                f"```python\n{c.solution[name].rstrip()}\n```" for name in c.files
            )
            for c, _ in s.holdout.panel()
        ],
    ]
    for group, answers in zip(groups, refs, strict=True):
        records.extend(
            {"identity": ident, "tokens": 10, "text": answer, "eos": True}
            for (ident, _), answer in zip(group, answers, strict=True)
        )
        records.append({"seconds": 10, "peak": 25})
    return records


def dump(records):
    return "\n".join(map(json.dumps, records)).encode()


@pytest.mark.parametrize(
    "fault",
    [
        "valid",
        "short",
        "precision",
        "token",
        "order",
        "eos",
        "cap",
        "time",
        "extra",
        "last",
    ],
)
def test_stream(fault):
    rows = [
        {
            "task_id": f"HumanEval/{i}",
            "prompt": "def f():\n",
            "canonical_solution": "    pass\n",
            "entry_point": "f",
        }
        for i in range(164)
    ]
    records = stream(rows)
    if fault == "short":
        records.pop()
    if fault == "precision":
        records[0]["plan"] = s.spec("nf4")
    if fault == "token":
        records[0]["plan"]["inputs"][1] = "a" * 64
    if fault == "order":
        records[1], records[2] = records[2], records[1]
    if fault == "eos":
        records[1]["eos"] = False
    if fault == "cap":
        records[1]["tokens"] = 769
    if fault == "time":
        records[-1]["seconds"] = float("nan")
    if fault == "extra":
        records[0]["text"] = "sensitive"
    if fault == "last":
        records[-2]["identity"]["style"] = "plain"
    if fault == "valid":
        _, groups = s.validate(dump(records), "fp32", s.panels(rows))
        assert [len(g[0]) for g in groups] == [164, 48]
    else:
        with pytest.raises(ValueError):
            s.validate(dump(records), "fp32", s.panels(rows))


@pytest.mark.skipif(
    os.getenv("MS8_SMALL_ONLINE") != "1", reason="pinned network assets"
)
def test_canonical():
    from transformers import AutoTokenizer

    rows = s.he.items()
    tok = AutoTokenizer.from_pretrained(
        os.getenv("MS8_SMALL_TOKENIZER", s.MODEL), revision=s.REV, padding_side="left"
    )
    assert list(map(len, s.prompts(tok, s.panels(rows)))) == [164, 48]
    out = s.grade(dump(stream(rows)), "fp32", rows)
    assert out["passed"] == 164 and len(out["both"]) == 24
    assert '"text"' not in json.dumps(out)
