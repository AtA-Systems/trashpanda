import json

import pytest

from scripts import ms8_corpus as corpus
from scripts import ms8_curriculum_large as large


def sample():
    return {
        "id": "a" * 32,
        "domain": "generic",
        "generation_algorithm": "self-instruct",
        "average_test_score": 1.0,
        "input": "Create a Python function to return the successor of any integer, positive or negative.",
        "output": '```python\ndef successor(n):\n    """Add exactly one to an integer."""\n    return n + 1\n```',
        "unit_tests": json.dumps(
            [f"assert successor({i}) == {i + 1}" for i in range(6)]
        ),
        "tests_execution_status": json.dumps(["pass"] * 6),
    }


def test_clean():
    item = corpus.extract(sample())
    assert item["entry"] == "successor" and len(item["checks"]) == 6
    assert "assert " not in large.prompt(item) and "assert " not in large.answer(item)
    assert large.split(item) == large.split({**item, "id": "0" * 32})
    other = sample()
    other["output"] = (
        other["output"]
        .replace("successor", "next_value")
        .replace("(n)", "(x)")
        .replace("return n", "return x")
    )
    other["unit_tests"] = other["unit_tests"].replace("successor", "next_value")
    assert corpus.extract(other)["structure"] == item["structure"]


@pytest.mark.parametrize(
    "change",
    [
        {"average_test_score": 0.9},
        {"tests_execution_status": "[]"},
        {"unit_tests": json.dumps(["assert True"] * 6)},
        {"unit_tests": json.dumps(["assert successor(2)==3"] * 6)},
        {"unit_tests": json.dumps(["assert wrong(0)"] * 6)},
        {"output": sample()["output"].replace("return n", "return eval(n)")},
        {
            "output": sample()["output"].replace(
                "def successor", "import sys\ndef successor"
            )
        },
    ],
)
def test_rejections(change):
    assert corpus.extract({**sample(), **change}) is None


def test_guest(tmp_path):
    pytest.importorskip("wasmtime")
    from pathlib import Path

    assets = Path("runs/ms8-wasi")
    if not (assets / "python.zip").exists():
        pytest.skip("WASI assets not installed")
    row = corpus.extract(sample())
    row["split"] = large.split(row)
    bad = {**row, "id": "b" * 32, "solution": row["solution"].replace("+ 1", "- 1")}
    (tmp_path / "candidates.jsonl").write_text(corpus.encode(row) + corpus.encode(bad))
    for _ in range(2):
        large.audit(tmp_path, assets, 0, 1)
    checks = [
        json.loads(x)
        for x in (tmp_path / "checks-0-of-1.jsonl").read_text().splitlines()
    ]
    assert [x["verdict"] for x in checks] == ["pass", "assertion"]
    with pytest.raises(ValueError, match="undersized"):
        large.publish(tmp_path, 1, True)


def test_split_verifier():
    from scripts.ms8_corpus_verify import disjoint, near

    source = corpus.extract(sample())
    alternate = {**source, "entry": "SUCCESSOR", "id": "other"}
    with pytest.raises(ValueError, match="entry"):
        disjoint(([source], [alternate]))
    with pytest.raises(ValueError, match="near-duplicate"):
        near(([source], [{**alternate, "instruction": source["instruction"] + " now"}]))
    assert (
        near(([source], [{"instruction": "Make a totally unrelated python task"}])) == 0
    )
