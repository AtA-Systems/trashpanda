import hashlib
import json
import shutil
import subprocess

import pytest

from scripts import ms8_repository_pool as pool


def edit(**kwargs):
    return dict(
        {
            "commit": "a" * 40,
            "subject": "Correct boundary condition",
            "repos": "foo/bar,foo/bar,other/bar",
            "license": "mit",
            "lang": "Python",
            "old_file": "src/c.py",
            "new_file": "src/c.py",
            "old_contents": "return_value = 0",
            "new_contents": "return_value = 1",
            "message": "unused",
            "stderr": "unused",
        },
        **kwargs,
    )


def test_aliases_and_minimum_fields():
    row = pool.select(edit())
    assert row["repos"] == ["foo/bar", "other/bar"]
    assert "message" not in row and "stderr" not in row
    assert pool.select(edit(repos=",".join(f"a/{i}" for i in range(33)))) == "aliases"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"license": "unknown"}, "license"),
        ({"license": "agpl-3.0"}, "license"),
        ({"old_file": "readme.md"}, "path"),
        ({"commit": "notasha"}, "commit"),
        ({"repos": ""}, "aliases"),
        ({"lang": "Ruby"}, "schema"),
        ({"old_contents": " "}, "empty_or_unchanged"),
        ({"new_contents": "return_value = 0\n"}, "empty_or_unchanged"),
        ({"subject": ""}, "empty_or_unchanged"),
        ({"new_contents": "界" * 12000}, "length"),
    ],
)
def test_rejections(changes, reason):
    assert pool.select(edit(**changes)) == reason


@pytest.mark.skipif(not shutil.which("zstd"), reason="requires zstd")
def test_verified_local_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "RESERVE", 0)
    data = b"".join(
        (json.dumps(x) + "\n").encode() for x in [edit(), edit(license="unknown")]
    )
    src = tmp_path / "sample.jsonl"
    src.write_bytes(data)
    spec = {
        "name": "sample",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    with pytest.raises(ValueError, match="digest"):
        pool.acquire(tmp_path, {**spec, "sha256": "0" * 64}, tmp_path)
    out = tmp_path / "sample.jsonl.zst"
    assert not out.exists() and not (tmp_path / "sample.json").exists()
    receipt = pool.acquire(tmp_path, spec, tmp_path)
    assert receipt["counts"] == {"kept": 1, "license": 1} and receipt["rows"] == 2
    assert json.loads(subprocess.check_output(["zstd", "-dc", out])) == pool.select(
        edit()
    )
    src.unlink()
    assert pool.acquire(tmp_path, spec) == receipt
    out.write_bytes(b"bad")
    with pytest.raises(ValueError, match="cached shard"):
        pool.acquire(tmp_path, spec)
