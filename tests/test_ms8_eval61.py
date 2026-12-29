import pytest

from scripts import ms8_eval61 as e


def stream(arm="stock", n=256):
    h = {
        "plan": e.plan(arm),
        "gpu": "Tesla T4",
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
        "transformers": "4.57.6",
        "load_s": 1,
    }
    rows = [{"id": i, "tokens": [e.b.EOS], "text": ""} for i in range(n)]
    return b"\n".join(map(e.b.encode, [h, *rows, {"seconds": 1, "peak": 2}]))


def test_pins():
    assert e.boundary()["cumulative"] == 273802
    assert e.plan("stock")["mask"] is None
    assert e.plan("masked")["mask"] == e.plan("qualify")["mask"]
    assert (
        e.plan("masked")["inputs"]
        == e.plan("stock")["inputs"]
        != e.plan("qualify")["inputs"]
    )
    assert e.plan("stock")["excluded"] == [123]


@pytest.mark.parametrize("arm", ["stock", "masked"])
def test_arm(arm):
    data = stream(arm)
    assert len(e.validate(arm, data, range(256))[1]) == 256
    for bad in [
        data.replace(b"151645", b"151644"),
        data.replace(b"2.14.1", b"2.14.2"),
        stream(n=255),
    ]:
        with pytest.raises(ValueError):
            e.validate(arm, bad, range(256))
    with pytest.raises(ValueError):
        e.validate(arm, data, reversed_keys())


def reversed_keys():
    return list(range(255, -1, -1))


def test_wrong_arm_and_dev_divergence():
    with pytest.raises(ValueError, match="plan"):
        e.validate("masked", stream(), range(256))
    with pytest.raises(ValueError, match="divergence"):
        e.validate("qualify", stream("qualify", 120), range(120))


def test_mask_corruption(tmp_path):
    for i in range(4):
        (tmp_path / f"part{i}.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="parts"):
        e.mask(tmp_path)
