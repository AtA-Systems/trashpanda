import json

import pytest

torch = pytest.importorskip("torch")
from scripts import ms6_s2h as h

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("lang", h.e.LANGS)
def test_panel(lang):
    rows = list(h.panel(lang))
    assert len(rows) == 16
    for docs, qs in rows:
        assert len(set(docs)) == 10
        assert len({tuple(sorted(s.split())) for s in docs[-4:]}) == 1
        for j in range(4):
            for w in ("familiar", "new"):
                assert docs[j // 2] in qs[w][j]
            target = [0, 1, 1, 0][j]
            for k in (6, 8):
                assert (
                    docs[j + 2] in docs[k + target]
                    and docs[j + 2] not in docs[k + 1 - target]
                )
    a = h.metrics(h.route("lex", None, lang, None)["scores"], "new")
    assert a["ties"] == 128 and a["swap"] == 0 and a["name32"] == 64


def test_exact_scoring():
    rows = []
    for i in range(16):
        group = []
        for j in range(4):
            v = [0] * 40
            for pos in [
                2 * i + j // 2,
                32 + j,
                36 + [0, 1, 1, 0][j],
                38 + [0, 1, 1, 0][j],
            ]:
                v[pos] = 1
            group.append(v)
        rows.append({"new": group})
    d = h.metrics(rows, "new")
    assert (
        d["both"] == 16
        and d["atomic"] == 64
        and d["swap"] == 128
        and d["mean_margin"] == 1
    )
    rows[0]["new"][2][39] = 0
    assert h.metrics(rows, "new")["both"] == 15
    assert h.similarity(torch.eye(2), torch.eye(2)) == 2


def test_receipt():
    if not h.REPORT.exists():
        pytest.skip("pre-score")
    data = json.loads(h.REPORT.read_bytes())
    h.check(data)
    assert 0 < data["end"] - data["start"] < 1800
    for key in h.MODELS:
        for lang in h.e.LANGS:
            r = data[key][lang]
            assert r["documents"] == 160 and r["queries"] == 162
            for w in ("name", "predicate"):
                assert h.metrics(r["scores"], w)["both"] == 0
