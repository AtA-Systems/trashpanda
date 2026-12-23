"""Synthetic private-bundle checks only."""

import json
import struct
from itertools import count

import pytest

pytest.importorskip("tldextract")
pytest.importorskip("zstandard")
from scripts import ms6_s2_pack as p

pytestmark = pytest.mark.unit


def domains(split):
    for i in count():
        name = f"publisher{i}.org"
        if p.partition(name) == split:
            yield name


def doc(band, i, domain, split="train", size=20000):
    # All lengths even; the initial ASCII byte puts the first switch inside é.
    text = f"{band:02}{i:07}" + "é" * ((size - 10) // 2) + "!"
    return {
        "lang": "eng" if split == "train" else "spa",
        "score": band + i % 2,
        "split": split,
        "domain": domain,
        "date": "2001",
        "id": f"{band}-{i}",
        "confidence": 0.99,
        "score_register": "IN",
        "url": "urn:synthetic",
        "row": i + 1,
        "text": text,
        "sha256": p.sha(text.encode()),
    }


def inputs(split):
    def rows(band):
        names = domains(split)
        for i in count():
            yield doc(band, i, next(names), split)

    return {b: rows(b) for b in (5, 7, 9)}


def test_training(tmp_path):
    rows = inputs("train")
    domain = next(domains("train"))

    # Reserve exactly 99,942 bytes; reject the next entire document.
    def first():
        for i, size in enumerate([20000] * 4 + [19942, 2000]):
            yield doc(5, i, domain, size=size)
        for i, name in enumerate(domains("train"), 6):
            if name != domain:
                yield doc(5, i, name)

    rows[5] = first()
    m = p.pack(tmp_path, "eng", "train", rows)
    assert p.verify(tmp_path, "eng", "train") == m
    assert m["domains"][domain] == {"bytes": 99942, "share": 99942 / 9994240}
    assert all(d["share"] <= 0.01 for d in m["domains"].values())
    rejected = [d for d in m["documents"] if "rejected" in d]
    assert any(d["id"] == "5-5" and d["used"] == 0 for d in rejected)
    raw = (tmp_path / "en.train.bin").read_bytes()
    assert len(raw) == 9994240
    assert (
        raw[:32768]
        == (doc(5, 0, domain)["text"] + doc(5, 1, domain)["text"]).encode()[:32768]
    )
    assert raw[32767] == 0xC3 and raw[163840] == 0xA9
    assert raw[32768:32770] == b"07" and raw[7 * 16384 : 7 * 16384 + 2] == b"09"
    ends = [
        x
        for (x,) in struct.iter_unpack("<q", (tmp_path / "en.train.ends").read_bytes())
    ]
    assert ends == [f["start"] + f["length"] for f in m["fragments"]]
    assert set(ends) >= {32768, 7 * 16384, 163840, 9994240}
    assert 16384 not in ends
    assert "é" not in json.dumps(m, ensure_ascii=False)
    assert all("text" not in d for d in m["documents"])


def test_validation(tmp_path):
    a = p.pack(tmp_path, "spa", "valid", inputs("valid"))
    assert a == p.verify(tmp_path, "spa", "valid")
    assert a == p.pack(tmp_path / "copy", "spa", "valid", inputs("valid"))
    assert a["bytes"] == 524288
    assert a["domain_cap"] is None
    for band, updates in [(5, 8), (7, 15), (9, 9)]:
        cursor = a["cursors"][str(band)]
        full, offset = divmod(16384 * updates, 20000)
        assert cursor["inspected"] == full + 1
        assert cursor["partial"]["offset"] == offset
        partial = a["documents"][cursor["partial"]["document"]]
        assert partial["id"] == f"{band}-{full}"
        assert partial["used"] == offset
    for ext in ("bin", "ends", "json", "json.sha256"):
        path = tmp_path / f"es.valid.{ext}"
        saved = path.read_bytes()
        path.write_bytes(saved[1:])
        with pytest.raises(ValueError):
            p.verify(tmp_path, "spa", "valid")
        path.write_bytes(saved)
    path = tmp_path / "es.valid.json"
    a["fragments"][0]["length"] -= 1
    blob = json.dumps(a, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    path.write_bytes(blob)
    (tmp_path / "es.valid.json.sha256").write_text(p.sha(blob) + "\n")
    with pytest.raises(ValueError, match="layout"):
        p.verify(tmp_path, "spa", "valid")


@pytest.mark.parametrize("case", ["shortage", "duplicate", "hash", "partition", "band"])
def test_reject(tmp_path, case):
    rows = inputs("train")
    d = next(rows[5])
    rows[5] = [d]
    if case == "duplicate":
        rows[5].append(d)
    elif case == "hash":
        d["text"] += "!"
    elif case == "partition":
        d["domain"] = next(domains("valid"))
    elif case == "band":
        d["score"] = 7
    with pytest.raises(ValueError, match=case):
        p.pack(tmp_path, "eng", "train", rows)
    assert not list(tmp_path.iterdir())


def test_no_overwrite(tmp_path):
    path = tmp_path / "es.valid.json.sha256"
    path.write_bytes(b"occupied")
    with pytest.raises(FileExistsError):
        p.pack(tmp_path, "spa", "valid", {})
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"occupied"


def test_mask_capacity():
    p._check_windows([77, *range(87, 512, 10), 512])
    with pytest.raises(ValueError, match="mask"):
        p._check_windows([512, 588, *range(598, 1024, 10), 1024])
