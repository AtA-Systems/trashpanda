"""Synthetic corpus invariants only; no model or scoring path."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import s16_data, s16b_text, s17a_data as data, s17a_text
from trashpanda.cognition import tasks

pytestmark = pytest.mark.unit


@pytest.fixture(scope='module')
def corpus():
    return data.panels()


def test_reservations_and_edits(corpus, monkeypatch):
    assert corpus == data.panels()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16c_text
    import s16d
    seen = s16c_text.panels()[2]
    seen.update(s16_data.facts(p) for pairs in s16d.panel().values() for p in pairs)
    val, test, blocked = corpus
    for groups, size in ((val, 32), (test, 128)):
        assert tuple(groups) == s16_data.GROUPS
        for group, worlds in groups.items():
            assert len(worlds) == size
            answers = Counter()
            field = 'instructions' if group == 'variables' else 'edges'
            for a, b, relevant, irrelevant in worlds:
                assert a[field] == b[field]
                left, right, changed, preserved = [tasks.execute(t)[0] for t in (a, b, relevant, irrelevant)]
                assert left != right and changed != left == preserved
                answers.update([left, right])
                for edit in (relevant, irrelevant):
                    assert {**edit, field: a[field]} == a
                    assert sum(x != y for x, y in zip(a[field], edit[field], strict=True)) == 1
                for task in (a, relevant, irrelevant):
                    key = s16_data.facts([task])
                    assert key not in seen
                    seen.add(key)
            assert len(answers) == 8 and set(answers.values()) == {size // 4}
    assert seen == blocked


@pytest.mark.parametrize('split,count', [('val', 2), ('test', 4)])
def test_matched_rendering(corpus, split, count):
    groups = corpus[split == 'test']
    before = deepcopy(groups)
    for group, worlds in groups.items():
        full = data.render_panel({group: worlds}, split, 'full', 'en')
        indices = [next(i for i in range(count) if s17a_text.render(w[0], 'en', split, i) == text)
                   for w, text in zip(worlds, full[::4], strict=True)]
        assert Counter(indices) == {i: len(worlds) // count for i in range(count)}
        for lang in data.LANGS:
            for condition in ('familiar', 'question', 'full'):
                expected = [s16b_text.render(t, lang, 'N0') if condition == 'familiar' else
                            s17a_text.render(t, lang, split, i, question_only=condition == 'question')
                            for w, i in zip(worlds, indices, strict=True) for t in w]
                assert data.render_panel({group: worlds}, split, condition, lang) == expected
    assert groups == before


def test_balanced_batches_and_coverage(corpus):
    val, test, blocked = corpus
    reserved = frozenset(blocked)
    for lang in data.LANGS:
        coverage = []
        for arm in data.ARMS:
            texts = [text for step in range(6) for text in data.render_train(data.batch(step, blocked), arm, lang)]
            assert max(len(t.split()) for t in texts) + 2 <= 96
            coverage.append(set(' '.join(texts).split()))
        assert coverage[0] == coverage[1] <= set(s16b_text.vocab(lang))
        for split, groups in (('val', val), ('test', test)):
            for condition in ('familiar', 'question', 'full'):
                texts = data.render_panel(groups, split, condition, lang)
                assert set(' '.join(texts).split()) <= coverage[0]
                assert max(len(t.split()) for t in texts) + 2 <= 96
    counts = {(g, k): Counter() for g in s16_data.GROUPS for k in (1, 2)}
    for step in (*range(6), data.STEPS - 2, data.STEPS - 1):
        rows = data.batch(step, blocked)
        assert len(rows) == 32 and rows == data.batch(step, reserved)
        seen = set()
        for i, group in enumerate(s16_data.GROUPS):
            part = rows[8*i:8*i+8]
            assert Counter(row[-1] for row in part) == {'en': 4, 'es': 4}
            assert len({tasks.execute(row[0])[0] for row in part}) == 8
            for first, second in zip(part[::2], part[1::2], strict=True):
                assert first[1:3] == second[1:3]
                key = s16_data.facts([first[0]])
                assert key == s16_data.facts([second[0]]) and key not in reserved and key not in seen
                seen.add(key)
                for k in (1, 2):
                    counts[group, k][first[k]] += 1
    for (_, k), hist in counts.items():
        assert set(hist) == set(range(3 if k == 1 else 12))
        assert max(hist.values()) - min(hist.values()) <= 1
    assert blocked == reserved
