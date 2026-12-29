"""CPU-only checks; only the WASI guest executes submitted programs."""

import hashlib
from unittest.mock import patch

import pytest

from scripts import ms8_wasi
from scripts.ms8_repair56 import grade, prompts
from scripts.ms8_small_repairs import cases

PANEL = cases()


def test_prompts():
    requests = prompts()
    assert len(requests) == len({key for key, _ in requests}) == 24
    for (key, text), case in zip(requests, PANEL, strict=True):
        assert key == case.key
        assert case.spec in text and case.public in text
        assert text.split("```")[1] == "python\n" + case.starter
        signature = case.starter.splitlines()[0]
        assert signature.startswith(f"def {case.entry}(")
        assert signature == case.solution.splitlines()[0] == case.mutant.splitlines()[0]
        assert "complete corrected function" in text and "code block only" in text
        assert all(line not in text for line in case.hidden.splitlines())
        assert case.solution.strip() not in text and case.mutant.strip() not in text


@pytest.mark.parametrize(
    "field,public,full",
    [
        ("solution", "pass", "pass"),
        ("starter", "assertion", "not_run"),
        ("mutant", "pass", "assertion"),
    ],
)
def test_panel_in_wasi(field, public, full):
    texts = [f"```python\n{getattr(case, field)}```\n" for case in PANEL]
    with patch.object(ms8_wasi, "grade", wraps=ms8_wasi.grade) as run:
        rows = grade(texts)
    calls = iter(run.call_args_list)
    for case, text, row in zip(PANEL, texts, rows, strict=True):
        assert row == {
            "key": case.key,
            "difficulty": case.difficulty,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "public": public,
            "full": full,
        }
        for hidden in [False, True] if public == "pass" else [False]:
            first, second = next(calls), next(calls)
            assert first == second
            source, tests, entry, assets = first.args
            assert (source, entry, assets) == (
                getattr(case, field),
                case.entry,
                ms8_wasi.ASSETS,
            )
            assert case.public in tests
            assert all((line in tests) == hidden for line in case.hidden.splitlines())
    assert next(calls, None) is None


def test_invalid_framing_never_runs():
    source = PANEL[0].solution
    block = f"```python\n{source}```"
    invalid = [
        "",
        source,
        "intro\n" + block,
        block + "\nextra",
        block + "\n" + block,
        block[:-3],
        block.replace("python", ""),
        block.replace("python", "js"),
        "```python\n \n```",
        block.replace("\n```", "```"),
    ]
    with patch.object(ms8_wasi, "grade") as run:
        rows = grade((invalid * 3)[:24])
        run.assert_not_called()
    assert all((r["public"], r["full"]) == ("invalid", "not_run") for r in rows)


def test_bad_python_is_not_repaired():
    row = grade(["```python\ndef carton_count(:\n```"] + [""] * 23)[0]
    assert (row["public"], row["full"]) == ("syntax", "not_run")


def test_disagreement_does_not_pass():
    with patch.object(ms8_wasi, "grade", side_effect=["pass", "timeout"]):
        row = grade(["```python\npass\n```"] + [""] * 23)[0]
    assert (row["public"], row["full"]) == ("unstable", "not_run")


@pytest.mark.parametrize("texts", [[""] * 23, [""] * 25, [None] * 24, "x" * 24])
def test_bad_batch(texts):
    with pytest.raises(ValueError):
        grade(texts)
