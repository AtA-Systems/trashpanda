import json

import pytest

from scripts import ms8_eval64 as e


def test_endpoint_plan():
    p = e.plan("scalar")
    assert p.pop("step") == 26614
    assert p.pop("state") == e.STATE
    assert p.pop("training") == e.RECEIPT
    assert p == dict(e.fixed.plan("masked"), arm="scalar")
    with pytest.raises(ValueError):
        e.plan("stock")


def test_corrupt_parts(tmp_path):
    pytest.importorskip("torch")
    for i in range(4):
        (tmp_path / f"part{i}.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="parts"):
        e.endpoint(tmp_path, tmp_path)


def test_validation_requires_trained_identity():
    header = {
        "plan": e.plan("scalar"),
        "torch": "2.14.1+cu130",
        "gpu": "Tesla T4",
        "transformers": "4.57.6",
        "cuda": "13.0",
        "load_s": 1,
    }
    rows = [{"id": i, "text": "", "tokens": [e.b.EOS]} for i in range(256)]

    def stream():
        return "\n".join(
            map(json.dumps, [header, *rows, {"seconds": 1, "peak": 1}])
        ).encode()

    assert e.validate("scalar", stream(), range(256))[1] == rows
    header["plan"] = e.fixed.plan("masked")
    with pytest.raises(ValueError, match="plan"):
        e.validate("scalar", stream(), range(256))
