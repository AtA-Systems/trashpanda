"""Offline synthetic fixtures only; optional acceptance tests use local WASI."""

import hashlib
import io

import pytest

from scripts import ms8_mbpp as mbpp


@pytest.fixture
def row():
    return {
        "task_id": 1,
        "source_file": "fixture",
        "prompt": "Return the square.",
        "code": "def helper(x): return x*x\ndef check(x): return helper(x)",
        "test_imports": ["import math"],
        "test_list": ["assert check(2) == math.sqrt(16)", "assert check(-3) == 9"],
    }


@pytest.mark.unit
def test_fail_closed(monkeypatch):
    with pytest.raises(ValueError, match="train or test"):
        mbpp.items("validation")
    monkeypatch.setattr(mbpp, "urlopen", lambda url, timeout: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        mbpp.items("test")


@pytest.mark.unit
@pytest.mark.parametrize("split", ["train", "test"])
def test_complete_shard(monkeypatch, row, split):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows = [row, dict(row, task_id=2)]
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    data = buf.getvalue()

    def fetch(url, timeout):
        assert url.endswith(
            f"/{mbpp.REVISION}/sanitized/{split}-00000-of-00001.parquet"
        )
        return io.BytesIO(data)

    monkeypatch.setattr(mbpp, "urlopen", fetch)
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(mbpp._SHARDS, split, (digest, 2))
    assert mbpp.items(split) == rows
    monkeypatch.setitem(mbpp._SHARDS, split, (digest, 3))
    with pytest.raises(ValueError, match="incomplete"):
        mbpp.items(split)


@pytest.mark.unit
def test_interface_only(row):
    row["code"] += "\ndef second(y, *, n=1): return y*n"
    row["test_list"].append("assert second(42) == 42")
    text = mbpp.prompt(row)
    assert row["prompt"] in text
    assert "def check(x):" in text and "def second(y, *, n=1):" in text
    for secret in ("helper", "x*x", "y*n", "assert", "math", "42"):
        assert secret not in text
    row["test_list"] = ["assert unknown()"]
    with pytest.raises(ValueError, match="no tested"):
        mbpp.prompt(row)


@pytest.mark.unit
def test_stems_after_import():
    human = {
        "entry_point": "f",
        "prompt": 'def f():\n import math\n """Square X!\n>>> f(3)\n9"""',
    }
    assert mbpp._stem("  square   Ｘ.") in mbpp._human_stems(human)


@pytest.mark.acceptance
def test_check_name_imports_last_assertion_and_isolation(row):
    pytest.importorskip("wasmtime")
    if not (mbpp.ms8_wasi.ASSETS / "python.zip").exists():
        pytest.skip("run python3 scripts/ms8_wasi.py setup first")
    assert mbpp.grade(row["code"], row) == "pass"
    assert mbpp.grade("def check(x): return 4", row) == "assertion"
    assert mbpp.grade("def check(x): return helper(x)", row) == "runtime"
    assert mbpp.grade("def check(:", row) == "syntax"
