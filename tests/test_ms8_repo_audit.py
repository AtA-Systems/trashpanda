import hashlib
import json
import shutil

import pytest

from scripts import ms8_repo_families as groups
from scripts import ms8_repository_pool as pool
from scripts.ms8_repo_audit import audit


@pytest.mark.skipif(not shutil.which("zstd"), reason="requires zstd")
def test_end_to_end_index(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "RESERVE", 0)
    row = {
        "commit": "b" * 40,
        "subject": "Fix sorting",
        "old_file": "src/test_sort.py",
        "new_file": "src/test_sort.py",
        "old_contents": "old",
        "new_contents": "new",
        "repos": "a/name,b/name",
        "license": "mit",
        "lang": "Python",
    }
    data = (json.dumps(row) + "\n").encode() * 2
    spec = {
        "name": "sample",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    (tmp_path / "sample.jsonl").write_bytes(data)
    pool.acquire(tmp_path, spec, tmp_path)
    groups.build(tmp_path)
    summary = audit(tmp_path, [spec])
    assert summary["raw_rows"] == summary["candidate_rows"] == 2
    assert summary["indexed_edits"] == summary["families"] == 1
    assert sum(x["fix_subject"] for x in summary["counts"].values()) == 1
    assert sum(x["test_path"] for x in summary["counts"].values()) == 1
    assert summary["verified_exercises"] == 0
    with pytest.raises(ValueError, match="inventory"):
        audit(tmp_path, [])
    path = tmp_path / "families.tsv"
    original = path.read_text()
    path.write_text(original.replace("b" * 40, "c" * 40))
    with pytest.raises(ValueError, match="indexed source"):
        audit(tmp_path, [spec])
    path.write_text(original + original.splitlines(keepends=True)[1])
    with pytest.raises(ValueError, match="duplicate candidate"):
        audit(tmp_path, [spec])
