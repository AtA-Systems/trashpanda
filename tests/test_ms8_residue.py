import json

import pytest

from scripts import ms8_residue as r

pytestmark = pytest.mark.unit


def test_panel():
    assert (
        r.digest(r.panel())
        == "1abbfc12f0a11689d479858418dba2890919708f3549d6dc4bcbbbd279dd4936"
    )
    for q, a in r.panel():
        x, m, *ops = map(int, r.re.findall(r"\d+", q))
        for k, b in zip(ops[::2], ops[1::2]):
            x = (x * k + b) % m
        assert r.extract(a) == x


def test_parse():
    assert r.extract("work\nFINAL: 07\n") == 7
    for bad in (
        "Final: 3.4",
        "Final: 5\nFinal: 5",
        "not final: 3",
        "Final: 7 units",
        "3",
    ):
        assert r.extract(bad) is None


def test_no_wrong_checkpoint():
    with pytest.raises(ValueError):
        r.run("III", "path")
    with pytest.raises(ValueError):
        r.run("TITA", None)


def test_score(tmp_path):
    p = tmp_path / "receipt"
    rows = r.panel()
    data = [
        {
            "arm": "III",
            "panel": r.digest(rows),
            "inputs": "a" * 64,
            "adapter": None,
            "parameters": 4022468096,
            "gpu": "Tesla T4",
        },
        *[
            {
                "index": i,
                "prediction": r.extract(a),
                "tokens": 99,
                "eos": True,
                "exact": True,
            }
            for i, (_, a) in enumerate(rows)
        ],
        {"inference_s": 1, "peak_bytes": 1},
    ]

    def check():
        p.write_text("\n".join(map(json.dumps, data)))
        return r.score(p)[0]

    assert check()["correct"] == 256
    data[1].update(prediction=None, exact=False, eos=False, tokens=r.CAP)
    assert check()["invalid"] == check()["capped"] == 1
    data[1]["index"] = 1
    with pytest.raises(ValueError):
        check()
    data.pop(1)
    with pytest.raises(ValueError):
        check()
