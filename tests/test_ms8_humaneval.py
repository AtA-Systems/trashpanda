import gzip
import hashlib
import io
import json
import os

import pytest

from scripts import ms8_humaneval as h

pytestmark = pytest.mark.unit


def record(i):
    return {
        "task_id": f"HumanEval/{i}",
        "prompt": 'def twice(n):\n    """Double n."""\n',
        "entry_point": "twice",
        "test": "private checks",
        "canonical_solution": "private reference",
    }


def serve(monkeypatch, rows):
    blob = gzip.compress(b"\n".join(json.dumps(row).encode() for row in rows))
    monkeypatch.setattr(h, "urlopen", lambda url, timeout: io.BytesIO(blob))
    monkeypatch.setattr(h, "SHA", hashlib.sha256(blob).hexdigest())


def test_original_rows_numeric_order(monkeypatch):
    rows = [record(i) for i in range(164)]
    serve(monkeypatch, reversed(rows))
    assert h.items() == rows


def test_digest_before_decompression(monkeypatch):
    monkeypatch.setattr(h, "urlopen", lambda url, timeout: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="digest"):
        h.items()


@pytest.mark.parametrize("last", [[], [163, 163], [164], [163, 164], ["0163"]])
def test_exact_coverage(monkeypatch, last):
    serve(monkeypatch, [record(i) for i in [*range(163), *last]])
    with pytest.raises(ValueError, match="duplicate|expected"):
        h.items()


@pytest.mark.parametrize("change", [{"test": " "}, {"prompt": 1}, {"extra": "x"}])
def test_schema(monkeypatch, change):
    serve(monkeypatch, [record(0) | change])
    with pytest.raises(ValueError, match="record"):
        h.items()


def test_prompt_only():
    row = record(0)
    request = h.prompt(row)
    assert request.endswith(row["prompt"])
    assert "complete Python function" in request and "signature" in request
    assert "private" not in request


def test_whole_code_without_execution():
    row = record(0)
    code = "import math\nraise AssertionError\n\ndef twice(n):\n    return n + n"
    assert h.extract(code, row) == code
    assert h.extract(f"```\n{code}\n```", row) == code
    text = f"Intro\n```text\nignore\n```\n```Python\n{code}\n```\n```py\nother\n```"
    assert h.extract(text, row) == code
    assert h.extract("return n + n", row) == "return n + n"


@pytest.mark.skipif(os.getenv("MS8_HUMANEVAL_ONLINE") != "1", reason="opt-in download")
def test_upstream_metadata():
    assert [r["task_id"] for r in h.items()] == [f"HumanEval/{i}" for i in range(164)]
