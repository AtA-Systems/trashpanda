import csv
import json
import shutil
import subprocess
import sys

import pytest

from scripts import ms8_repo_families as families

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not shutil.which("zstd"), reason="needs zstd CLI"),
]


def candidate(i, *repos):
    return {
        "commit": f"{i:040x}",
        "repos": list(repos),
        "old_file": "a.py",
        "new_file": "b.py",
        "old_contents": f"private source {i}",
        "new_contents": f"revision {i}",
        "subject": "private message",
        "license": "MIT",
    }


def shard(folder, rows, name="a"):
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path = folder / f"{name}.jsonl.zst"
    path.write_bytes(subprocess.check_output(["zstd", "-qc"], input=data))
    return path


def outputs(folder):
    tsv = (folder / "families.tsv").read_text()
    report = (folder / "families.json").read_text()
    assert "private" not in tsv + report
    reader = csv.DictReader(tsv.splitlines(), delimiter="\t")
    assert reader.fieldnames == ["commit", "family", "split", "shard", "line"]
    return list(reader), json.loads(report)


def test_cli_transitive_cross_shard(tmp_path):
    rows = [
        candidate(1, " Team/First ", "team/Second"),
        candidate(2, "TEAM/FIRST"),
        candidate(3, "fork/second"),
        candidate(4, "x/third"),
    ]
    rows[2]["new_contents"] = "ab " * 256
    rows[3]["old_contents"] = "\n ab\t\n" * 256
    shard(tmp_path, rows[2:], "z")
    shard(tmp_path, rows[:2])
    subprocess.run(
        [sys.executable, "-m", "scripts.ms8_repo_families", tmp_path], check=True
    )
    kept, summary = outputs(tmp_path)
    assert summary["distinct_aliases"] == 4
    assert summary["distinct_basenames"] == 3
    assert summary["groups"] == len({r["family"] for r in kept}) == 1
    assert len({r["split"] for r in kept}) == 1
    assert summary["candidate_only"] and not summary["decontaminated"]
    assert len(kept) == 4
    for r in kept:
        offset = {"a.jsonl.zst": 0, "z.jsonl.zst": 2}[r["shard"]]
        assert int(r["commit"], 16) == offset + int(r["line"])


@pytest.mark.parametrize(
    "n,length,groups,skipped", [(10, 512, 1, 0), (11, 512, 11, 1), (2, 511, 2, 0)]
)
def test_source_limits(tmp_path, n, length, groups, skipped):
    rows = [candidate(i, f"owner/r{i % n}") for i in range(n + 4)]
    for row in rows:
        row["old_contents"] = "x " * length
    shard(tmp_path, rows)
    families.build(tmp_path)
    kept, summary = outputs(tmp_path)
    assert len({r["family"] for r in kept}) == groups
    assert summary["common_hashes_skipped"] == skipped


def test_global_dedup_and_order_independent_cap(tmp_path):
    rows = [candidate(i, "owner/repo") for i in range(80)]
    rows.append(dict(candidate(90, "owner/repo"), commit=rows[11]["commit"].upper()))
    rows.append(
        dict(
            candidate(91, "fork/other"),
            old_contents="private\nsource 0",
            new_contents=" revision  0 ",
        )
    )
    selections = []
    for order in (rows, rows[::-1]):
        shard(tmp_path, order)
        families.build(tmp_path)
        kept, summary = outputs(tmp_path)
        assert summary["duplicates_removed"] == {"commit": 1, "pair": 1}
        assert summary["before_cap"] == 80
        assert len(kept) == summary["after_cap"]
        assert len({r["commit"] for r in kept}) == len(kept)
        assert max(sum(s["family"] == r["family"] for s in kept) for r in kept) == 32
        for split, counts in summary["splits"].items():
            assert counts["after_cap"] == sum(r["split"] == split for r in kept)
        selections.append([(r["commit"], r["family"], r["split"]) for r in kept])
    assert selections[0] == selections[1]


def test_candidate_partition_weights():
    buckets = [families.partition(i.to_bytes(16, "big")) for i in range(10000)]
    for split, expected in (("train", 9000), ("dev", 500), ("holdout", 500)):
        assert abs(buckets.count(split) - expected) < 150


def test_failed_rerun_keeps_outputs(tmp_path):
    shard(tmp_path, [candidate(1, "a/b")])
    families.build(tmp_path)
    original = outputs(tmp_path)
    bad = shard(tmp_path, [candidate(2, *["x/y"] * 33)], "b")
    with pytest.raises(ValueError, match=r"b.jsonl.zst:1"):
        families.build(tmp_path)
    assert outputs(tmp_path) == original
    bad.write_bytes(b"corrupt")
    with pytest.raises(subprocess.CalledProcessError):
        families.build(tmp_path)
    assert outputs(tmp_path) == original
