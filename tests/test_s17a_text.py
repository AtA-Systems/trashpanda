"""Synthetic grammar audit only. Never builds study panels or loads a model."""
from collections import Counter
from copy import deepcopy
import random
import re

import pytest

from scripts import s16_data, s16b_text as base
from scripts.s17a_text import render
from trashpanda.cognition.language import Tokenizer

pytestmark = pytest.mark.unit
BANKS = {'train': 12, 'val': 2, 'test': 4}
IDS = re.compile(r'\b[elv][0-7]\b')


def parts(task, lang, bank, index):
    rows = task.get('edges') or task['instructions']
    common = base.render(task, lang, 'N0').split(' . ', len(rows))
    prefix = ' . '.join(common[:-1]) + ' . '
    probe = render(task, lang, bank, index, question_only=True)
    assert probe.startswith(prefix)
    question = probe[len(prefix):]
    text = render(task, lang, bank, index)
    assert text.endswith(' ' + question)
    return text[:-(len(question) + 1)], question


@pytest.mark.parametrize('lang', ['en', 'es'])
@pytest.mark.parametrize('domain', ['graph', 'variables'])
def test_actual_coverage_and_rendering(lang, domain):
    rng = random.Random(1700)
    groups = ['variables'] if domain == 'variables' else ['one', 'early', 'late']
    pairs = [s16_data.draw(rng, g) for g in groups for _ in range(24)]
    common = {word for pair in pairs for t in pair for i in range(3)
              for word in base.render(t, lang, f'N{i}').split()}
    tokenizer = Tokenizer(base.vocab(lang))
    for bank, count in BANKS.items():
        for i in range(count):
            texts = []
            for pair in pairs:
                a, b = pair
                facts, query = parts(a, lang, bank, i)
                other, second = parts(b, lang, bank, i)
                assert facts == other and query != second
                for task, q in zip(pair, (query, second)):
                    if domain == 'graph':
                        assert base._THEN[lang].join(task['labels']) in q
                        expected = [task['start'], *task['labels']]
                        rows = task['edges']
                    else:
                        expected = [task['target']]
                        rows = [row[1:] for row in task['instructions']]
                    assert Counter(IDS.findall(q)) == Counter(expected)
                    ids = IDS.findall(facts)
                    n = len(rows[0])
                    assert len(ids) == n * len(rows)
                    for j, row in enumerate(rows):
                        assert Counter(ids[j*n:(j+1)*n]) == Counter(row)
                    for only in (False, True):
                        text = render(task, lang, bank, i, only)
                        assert text == render(deepcopy(task), lang, bank, i, only)
                        if bank == 'train' and i < 3 and not only:
                            assert text == base.render(task, lang, f'N{i}')
                        assert text == ' '.join(text.lower().split())
                        assert set(text.split()) <= common
                        texts.append(text)
            length = max(len(t.split()) + 2 for t in texts)
            assert length <= 96
            tokens = tokenizer.batch(texts)
            assert tokens.shape[1] == length
            assert Tokenizer.UNK not in tokens


@pytest.mark.parametrize('lang', ['en', 'es'])
@pytest.mark.parametrize('group', s16_data.GROUPS)
def test_distinct_frames_and_no_historical_assessment(lang, group):
    t = s16_data.draw(random.Random(42), group)[0]
    n = len(t.get('edges') or t['instructions'])
    seen_facts, seen_queries = set(), set()

    def skeleton(text):
        return re.sub(r'[^\w ]', '', IDS.sub('id', text)).split()

    for family in ('VF', 'PF', 'VQ', 'PQ'):
        chunks = base.render(t, lang, family).split(' . ', n)
        if family.endswith('F'):
            seen_facts.add(tuple(skeleton(' '.join(chunks[:-1]))))
        seen_queries.add(tuple(skeleton(chunks[-1])))
    for bank, count in BANKS.items():
        for i in range(count):
            facts, q = parts(t, lang, bank, i)
            for frame, seen in ((facts, seen_facts), (q, seen_queries)):
                key = tuple(skeleton(frame))
                assert key not in seen, (bank, i, frame)
                seen.add(key)
        for i in (-1, count):
            with pytest.raises(IndexError):
                render(t, lang, bank, i)
