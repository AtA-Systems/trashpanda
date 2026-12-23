from contextlib import closing

import pytest

pytest.importorskip("tldextract")
pytest.importorskip("zstandard")
from scripts.ms6_s2_overlap import Index, normal, sha

pytestmark = pytest.mark.unit


def doc(text, lang="eng", split="train"):
    return {"text": text, "lang": lang, "split": split, "sha256": sha(text.encode())}


def test_reopen_and_cross_language(tmp_path):
    p = tmp_path / "groups.sqlite"
    text = " ".join(f"word{i}" for i in range(100))
    with closing(Index(p)) as db:
        assert db.add(doc(text)) is None
    with closing(Index(p)) as db:
        assert db.add(doc(text, "spa")) == "exact"
        assert db.add(doc(text.replace("word8 ", "new "), "spa")) == "near"
        assert db.add(doc("the station is on the hill near Valle Verde")) is None
        assert (
            db.add(doc("La casa de Valle Verde está lejos de la colina", "spa"))
            == "reserved-name"
        )
        assert (
            db.add(doc("blue water runs beneath the railroad bridge"), ["river123"])
            is None
        )
        assert (
            db.add(
                doc("the cargo boat turns under the bright sun", split="valid"),
                ["river123"],
            )
            == "reserved-name"
        )
        assert db.db.execute("SELECT count(*) FROM docs").fetchone()[0] == 3
    assert normal("San José de los Altos") == normal("San Jose los Altos")


def test_fail_closed(tmp_path):
    p = tmp_path / "groups.sqlite"
    with pytest.raises(ValueError):
        Index(p, 1)
    with closing(Index(p)) as db:
        with pytest.raises(ValueError, match="hash"):
            db.add({**doc("first"), "text": "changed"})
        with pytest.raises(ValueError, match="five"):
            db.add(doc("short"))
