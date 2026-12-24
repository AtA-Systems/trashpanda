import json

import pytest

pytest.importorskip("torch")
from scripts import ms6_s2i as s

pytestmark = pytest.mark.unit


def test_design():
    rows = list(s.cases())
    assert len(rows) == 640
    assert len({r[3] for r in rows}) == 128
    assert len({t for r in rows for t in r[4]}) == 160
    for _, task, _, q, texts, gold, other in rows:
        assert q.endswith("?") and all(gold in t for t in texts)
        if task == "swap":
            assert len(texts) == 2 and sorted(texts[0].split()) == sorted(
                texts[1].split()
            )
            name = next(s.e.nonce(k) for k in range(80, 112) if s.e.nonce(k) in q)
            for i, text in enumerate(texts):
                clause = next(c for c in text.split(".") if name in c)
                assert (gold in clause) == (i == 0)
        else:
            assert other in texts[0] and other != gold
    perfect = [[[r[5], 1 - i] for i in range(len(r[4]))] for r in rows]
    assert all(v["families"] == 16 for v in s.summary(perfect).values())
    for r in perfect:
        if len(r) == 2:
            r[1][1] = 1
    assert s.summary(perfect)["new-swap"]["support"] == 0


def test_decoder():
    assert s.decode(
        "A 2040-01", [[0, 1], [2, 6], [6, 7], [7, 9]], [0, 3, 1, 1], [0, 0, 0, 4]
    ) == ["2040-01", 7]
    assert s.decode("ab", [[0, 1], [1, 2]], [1, 1], [1, 1]) == ["a", 2]
    assert s.decode(
        "abcdefghijk", [[i, i + 1] for i in range(11)], [2] + [0] * 10, [0] * 10 + [1]
    ) == ["a", 2]


def test_receipt():
    if not s.REPORT.exists():
        pytest.skip("pre-score")
    r = json.loads(s.REPORT.read_bytes())
    s.verify(r)
    assert (r["passages"], r["questions"]) == (160, 128)
    for w in ("new", "familiar"):
        for t in ("quantity", "date", "swap"):
            cases = [
                (c, p)
                for c, p in zip(s.cases(), r["predictions"], strict=True)
                if c[:2] == (w, t)
            ]
            n = 8 if t == "swap" else 6
            ok = [p[0][1] > p[1][1] if n == 8 else p[0][0] == c[5] for c, p in cases]
            assert (
                sum(all(ok[i : i + n]) for i in range(0, len(ok), n))
                == r["metrics"][w + "-" + t]["families"]
            )
