import json
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("transformers")
torch = pytest.importorskip("torch")
from scripts import probe_ms6_pretrained as p

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("lang", ["en", "es"])
def test_screen(lang):
    rows = list(p.questions(lang))
    assert Counter(x[0] for x in rows) == {
        "swap": 32,
        "agent": 108,
        "reference": 108,
        "name": 64,
        "date": 64,
        "quantity": 64,
    }
    assert all(q and (val is None or val in s) for _, _, q, s, val in rows)
    for i in range(0, 32, 4):
        a, b, c, d = rows[i : i + 4]
        assert a[4] == d[4] != b[4] == c[4] and a[3] == b[3] != c[3] == d[3]
    for a, b in zip(rows[32:224:2], rows[33:224:2], strict=True):
        assert a[:3] == b[:3] and a[4] in b[3] and b[4] is None and "Rosa" in b[3]
    stats = p.summarize(rows, [(v or "", 1 if v else -1) for *_, v in rows])
    assert stats["date"]["complete"] == 8 and stats["swap"]["exact"] == 32
    assert stats["name"]["abstained"] == 32 and stats["agent"]["complete"] == 36


def test_pool_and_context_only():
    hidden = torch.arange(5.0).reshape(5, 1)
    assert p.pool(
        hidden, [(0, 0), (0, 1), (1, 2), (2, 3), (0, 0)], "Éla", [(0, 2), (2, 4), None]
    ).tolist() == [1.0, 2.5, 0.0]
    assert p.decode(
        [2, 99, 1, 1],
        [2, 99, 1, 2],
        [(0, 0), (0, 2), (0, 1), (1, 3)],
        [None, 0, 1, 1],
        "Éla",
    ) == ("Éla", -1)


def test_record_if_present():
    receipt = Path(p.INPUTS).with_name("COG-EXP-020S2D.json")
    if not receipt.exists():
        pytest.skip("pre-score freeze")
    data = json.loads(receipt.read_bytes())
    assert set(data) == set(p.ROUTES)
    for key, langs in p.ROUTES.items():
        assert data[key]["panel"] == p.probe.panel_hash()
        for lang in langs:
            r = data[key]["routes"][lang]
            assert r["qa"] == p.summarize(list(p.questions(lang)), r["predictions"])
            for task in p.probe.TASKS:
                for score in r["probe"][task].values():
                    assert (
                        sum(score["per_variant"]) == score["items"]
                        and 0 <= score["families"] <= score["pairs"] <= 36
                    )
