"""Tiny source files and synthetic tier boundaries, no downloads or inference."""

import pytest

pytest.importorskip("orjson")
pytest.importorskip("tldextract")
zstd = pytest.importorskip("zstandard")
from scripts import ms6_s2_corpus as c
from scripts import ms6_s2_pack as p

pytestmark = pytest.mark.unit


def test_ordinals_and_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        c.s, "first_shard", lambda root, lang, score: f"https://example.org/eng/{score}"
    )
    monkeypatch.setattr(
        c.s, "eligible", lambda d, lang: {"text": d["text"], "split": d["split"]}
    )
    text = "This is a full length test paragraph with sufficient prose. " * 12
    for score in (5, 6):
        rows = [
            {"text": text, "split": "train", "web-register": {"IN": 0.9}},
            {"text": text, "split": "coverage", "web-register": {"IN": 0.9}},
            {"text": "", "split": "train"},
        ]
        rows += [rows[-1]] * 1021 + [rows[0]]
        cache = tmp_path / f"eng{score}"
        cache.write_bytes(
            zstd.ZstdCompressor().compress(b"".join(c.encode(d) for d in rows) + b"{")
        )
        info = c.extract(tmp_path, tmp_path / "pool", "eng", score)
        assert (
            info["rows"] == 1025
            and info["counts"]["train"] == 2
            and info["counts"]["reserved"] == 1
        )
        assert c.extract(tmp_path, tmp_path / "pool", "eng", score) == info
    output = list(c.ordered(tmp_path / "pool", "eng", 5, "train", True))
    assert [(d["score"], d["row"]) for d in output] == [
        (5, 1),
        (6, 1),
        (5, 1025),
        (6, 1025),
    ]
    (tmp_path / "pool/eng-5.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="altered"):
        list(c.ordered(tmp_path / "pool", "eng", 5, "train", False))


def test_tier_prefix_and_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(p, "UPDATE", 512)
    monkeypatch.setattr(p, "partition", lambda domain: "train")

    def candidates(band):
        for i in range(40000):
            text = f"{band}-{i} " + ("z" * 1080 if i < 200 else "x" * 22000)
            yield {
                "lang": "eng",
                "split": "train",
                "domain": f"{band}-{i}.test",
                "row": i + 1,
                "date": "2025",
                "confidence": 0.99,
                "id": str(i),
                "score_register": "IN",
                "score": band,
                "url": "https://example.org",
                "sha256": p.sha(text.encode()),
                "text": text,
            }

    with pytest.raises(ValueError, match="unsupported tier"):
        p.pack(
            tmp_path / "bad",
            "eng",
            "train",
            {b: candidates(b) for b in (5, 7, 9)},
            updates=61000,
        )
    first = p.pack(
        tmp_path / "first", "eng", "train", {b: candidates(b) for b in (5, 7, 9)}
    )
    full = p.pack(
        tmp_path / "full",
        "eng",
        "train",
        {b: candidates(b) for b in (5, 7, 9)},
        updates=6100,
    )
    assert (
        first["bytes"] == 610 * 512
        and p.verify(tmp_path / "first", "eng", "train") == first
    )
    assert (
        full["bytes"] == 6100 * 512
        and p.verify(tmp_path / "full", "eng", "train") == full
    )
    for ext in ["bin", "ends"]:
        filename = f"en.train.{ext}"
        assert (
            (tmp_path / "full" / filename)
            .read_bytes()
            .startswith((tmp_path / "first" / filename).read_bytes())
        )
