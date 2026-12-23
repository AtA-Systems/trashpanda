"""CPU-only S2 preparation checks; optional packages match the PEP 723 runner."""

import json

import pytest

pytest.importorskip("tldextract")
zstd = pytest.importorskip("zstandard")
from scripts import ms6_s2_prepare as prep

pytestmark = pytest.mark.unit


def test_partition_and_pinned_map(tmp_path):
    assert sorted(prep.START.values()) == [
        0,
        600,
        650,
        710,
        740,
        770,
        800,
        830,
        850,
        870,
        890,
        910,
        930,
    ]
    assert prep.partition("example.org") == "valid"
    (tmp_path / "eng.map").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prep.first_shard(tmp_path, "eng", 7)


def test_range_mismatch_is_not_appended(tmp_path, monkeypatch):
    import io

    response = io.BytesIO(b"bad")
    response.status = 206
    response.headers = {"Content-Range": "bytes 0-2/8"}
    monkeypatch.setattr(prep.urllib.request, "urlopen", lambda *a, **kw: response)
    path = tmp_path / "prefix"
    path.write_bytes(b"ok")
    with pytest.raises(ValueError, match="wrong byte range"):
        prep.extend(path, "https://example.org/", 5)
    assert path.read_bytes() == b"ok"


def test_prefix_order_and_partial_record(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prep,
        "first_shard",
        lambda root, lang, score: f"https://example.org/{lang}/{score}",
    )
    for i in (5, 6):
        raw = b"".join(json.dumps(n).encode() + b"\n" for n in range(1025)) + b"{"
        (tmp_path / f"eng{i}").write_bytes(zstd.ZstdCompressor().compress(raw))
    receipt = {}
    stream = prep.band_rows(tmp_path, "eng", 5, receipt)
    assert [next(stream)[3] for _ in range(2049)] == [5] * 1024 + [6] * 1024 + [5]
    with pytest.raises(ValueError, match="extend prefix"):
        next(stream)
    assert sorted(v["rows"] for v in receipt.values()) == [1024, 1025]


def test_reject_unsafe_and_out_of_scope_rows():
    row = dict(
        filter="keep",
        pii=[],
        id="id",
        ts="2026-01-01",
        u="https://example.org",
        text="word " * 500,
        lang=["eng_Latn"],
        prob=[0.99],
        **{"web-register": {"IN": 0.6}},
    )
    assert prep.eligible({**row, "pii": [[0, 2]]}, "eng") == "metadata"
    assert prep.eligible({**row, "prob": [0.89]}, "eng") == "language"
    assert prep.eligible(row, "spa") == "language"
    assert prep.EXCLUDE.search("Traducido por")
    assert prep.EXCLUDE.search("en.wikipedia.org")


def test_strict_gate_and_sample_integrity(monkeypatch):
    monkeypatch.setattr(prep, "partition", lambda domain: "coverage")
    rows = [
        {
            "number": i,
            "domain": str(i),
            "text": str(i),
            "sha256": prep.sha(str(i).encode()),
            "score": 5 if i < 40 else 7 if i < 140 else 9,
            "lang": "spa",
        }
        for i in range(200)
    ]
    ratings = [
        {
            "number": i,
            "usable": i < 190,
            "news": i < 20,
            "explanation": i < 20,
            "public": i < 20,
            "region": "unknown",
            "reason": "fixture",
        }
        for i in range(200)
    ]
    assert prep.assess(rows, ratings, "spa")["passed"]
    ratings[189]["usable"] = False
    assert not prep.assess(rows, ratings, "spa")["passed"]
    ratings[189]["usable"] = True
    ratings[19]["public"] = False
    assert not prep.assess(rows, ratings, "spa")["passed"]
    with pytest.raises(ValueError, match="missing"):
        prep.assess(rows, ratings[:-1] + ratings[:1], "spa")
    rows[1]["text"] = "tamper"
    with pytest.raises(ValueError, match="changed"):
        prep.assess(rows, ratings, "spa")
