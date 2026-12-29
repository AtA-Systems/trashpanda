import json

import pytest

from scripts import ms8_eval67 as e


def test_identity():
    plan = e.plan("b")
    assert (
        plan["mask"]
        == "544cec2ca0de5da7a2916cb2009e3c4691a2f3a80920373d35f921b521f501e6"
    )
    assert (
        plan["state"]
        == "5a96fd2b320d05f32c81babc6a08b8774fb4c324fbc09e415252aa01fc394341"
    )
    for k, v in e.fixed.plan("masked").items():
        if k not in ("arm", "mask"):
            assert plan[k] == v
    with pytest.raises(ValueError, match="unregistered"):
        e.plan("a")
    with pytest.raises(ValueError, match="audit"):
        e.check("b", {**e.expected("b"), "mask": e.fixed.plan("masked")["mask"]})


def test_corrected_c_identity():
    plan = e.plan("c")
    assert e.TRAIN["c"] == 69
    assert plan["mask"] == e.fixed.plan("masked")["mask"]
    assert e.receipt("c")["plan"]["initialization"] == "stock"
    assert (
        plan["state"]
        == "074e53bb524dd5d6c75e926a7927bb6fabfdb7df5f9a329859162d9307cc5223"
    )
    with pytest.raises(ValueError, match="audit"):
        e.check("c", e.expected("b"))


def test_d_matches_b_mask_not_endpoint():
    plan = e.plan("d")
    assert e.TRAIN["d"] == 71
    assert plan["mask"] == e.plan("b")["mask"]
    assert e.receipt("d")["plan"]["initialization"] == "stock"
    assert (
        plan["state"]
        == "c5d538023a049627a13a7e6f1e6cf1dd6ec3118390cb03d4e651e4890d8bb86e"
    )
    with pytest.raises(ValueError, match="audit"):
        e.check("d", e.expected("b"))


def test_tamper(monkeypatch):
    monkeypatch.setitem(e.PINS, "b", "x")
    with pytest.raises(ValueError, match="digest"):
        e.receipt("b")


def test_bad_parts(tmp_path):
    pytest.importorskip("torch")
    for i in range(4):
        (tmp_path / f"part{i}.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="parts"):
        e.endpoint("b", tmp_path)


def test_streams():
    with pytest.raises(ValueError, match="incomplete"):
        e.grade_code("b", b"{}\n" * 239)
    h = {
        "plan": e.plan("b"),
        "torch": "2.14.1+cu130",
        "gpu": "Tesla T4",
        "transformers": "4.57.6",
        "cuda": "13.0",
        "load_s": 1,
    }
    rows = [{"id": i, "tokens": [e.b.EOS], "text": ""} for i in range(256)]

    def stream():
        return "\n".join(
            map(json.dumps, [h, *rows, {"seconds": 1, "peak": 1}])
        ).encode()

    assert e.validate("b", stream(), range(256))[1] == rows
    h["plan"]["arm"] = "scalar"
    with pytest.raises(ValueError, match="plan"):
        e.validate("b", stream(), range(256))
