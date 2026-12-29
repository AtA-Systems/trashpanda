import pytest

from scripts import ms8_repair as repair
from scripts.ms8_traincases import cases as train
from scripts.ms8_transfer14 import checkpoint, fresh_panel, panel

pytestmark = pytest.mark.unit


def test_fresh_pairs_and_scoped_replay():
    original = repair.panel
    others = [c for c, _ in original()] + list(train())
    assert not {c.key for c, _ in panel()} & {c.key for c in others}
    assert not {repair.request(c, s) for c, s in panel()} & {
        repair.request(c, s) for c in others for s in ("plain", "negative")
    }
    with pytest.raises(RuntimeError), fresh_panel():
        assert repair.panel() == panel()
        assert len(panel()) == 24
        raise RuntimeError("simulate failure")
    assert repair.panel is original


def test_require_checkpoint():
    assert checkpoint("stock", None, None) is None
    for args in [
        ("stock", "path", "digest"),
        ("target", None, None),
        ("mask-random", "path", None),
        ("other", None, None),
    ]:
        with pytest.raises(ValueError):
            checkpoint(*args)


def test_mask_uses_final_indices_only(monkeypatch):
    specialize = pytest.importorskip("scripts.ms8_specialize")

    def fake(path, sha, spec):
        assert spec["arm"] == "target" and spec["steps"] == 64
        return {"step": int(path)}

    monkeypatch.setattr(specialize, "restore", fake)
    assert checkpoint("mask-target", "64", "sha") == {"step": 64}
    with pytest.raises(ValueError, match="not final"):
        checkpoint("target", "8", "sha")


def test_exact_discordances():
    from scripts.ms8_transfer14 import paired

    ids = [c.key for c, s in panel() if s == "plain"]
    assert paired(set(), set()) == {"wins": [], "losses": [], "ties": 12, "p": 1.0}
    assert paired(set(ids[:6]), set())["p"] == 2 / 64
    assert paired(set(ids[:3]), set(ids[2:5]))["p"] == 1.0
    with pytest.raises(ValueError):
        paired({"outside"}, set())
