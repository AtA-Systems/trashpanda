import json

import pytest

from scripts import ms8_compare57 as c


def stock():
    audit = {
        "base": c.BASE,
        "changed": [0] * 66,
        "selected_sha256": "a" * 64,
        "state": None,
    }
    h = c.baseline()["header"]
    return [
        {"arm": "stock", "audit": audit, "header": h, "inputs": "b" * 64},
        *[
            {"identity": i, "tokens": 1, "text": "private", "eos": True}
            for i, _ in c.fresh()
        ],
        {"seconds": 2, "peak": h["resident"]},
    ]


def encode(rows):
    return "\n".join(map(json.dumps, rows)).encode()


def test_stock():
    out = c.grade(encode(stock()), "stock")
    assert len(out["repairs"]) == 24 and "matched_panels" not in out
    assert all(r["public"] == "invalid" and "text" not in r for r in out["repairs"])


def test_reject():
    for index, key, value in [
        (0, "arm", "trained"),
        (1, "identity", {}),
        (2, "eos", False),
        (-1, "seconds", 0),
    ]:
        rows = stock()
        rows[index][key] = value
        with pytest.raises(ValueError):
            c.grade(encode(rows), "stock")
    with pytest.raises(ValueError):
        c.grade(encode(stock()[:-1]), "stock")


def test_final():
    report = json.loads(
        c.Path("reports/cognition/COG-EXP-056-refined.json").read_bytes()
    )["records"]["26614"]
    audit = {
        "base": report["base"],
        "changed": report["changed"],
        "selected_sha256": c.VALUES,
        "state": report["state"],
    }
    c.check("trained", audit)
    with pytest.raises(ValueError):
        c.check("scramble", audit)


def test_modified_framing(tmp_path, monkeypatch):
    rows = stock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(c, "baseline", lambda: {"header": rows[0]["header"]})
    prior = c.Path("reports/cognition/COG-EXP-057-stock.json")
    prior.parent.mkdir(parents=True)
    prior.write_text(json.dumps({"inputs": rows[0]["inputs"]}))
    rows[0]["arm"] = "scramble"
    rows[0]["audit"]["changed"] = [1] * 66
    rows[1:1] = [{"index": i} for i in range(214)]
    monkeypatch.setattr(c.old.he, "items", list)

    def paired(stream, arm, items):
        lines = stream.splitlines()
        assert len(lines) == 215 and arm == "fp32"
        assert json.loads(lines[-1]) == {"index": 213}
        return {"passed": 1}

    monkeypatch.setattr(c.old, "grade", paired)
    assert c.grade(encode(rows), "scramble")["matched_panels"] == {"passed": 1}
    rows[0]["inputs"] = "c" * 64
    with pytest.raises(ValueError, match="input drift"):
        c.grade(encode(rows), "scramble")
