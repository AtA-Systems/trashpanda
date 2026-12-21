"""Training-only checks; reserve identities, never render or score panels."""
from collections import defaultdict
from itertools import permutations
import re

import pytest

from scripts import s18_bank, s18_frames as f
from scripts.s18b_data import batch, resolve

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module')
def rows():
    return [row for step in range(256) for row in batch(step)]


def test_batch_replay_and_bounds(rows):
    assert len(rows) == 256 * 16
    for step in (4999, 255, 3, 0):
        actual = batch(step)
        assert len(actual) == 16
        assert actual == batch(step)
        if step < 256:
            assert actual == rows[16 * step:16 * step + 16]
    concepts = set()
    answers = {}
    for row in rows:
        assert type(row) is dict and set(row) == {
            'passage', 'question', 'facts', 'query', 'answer', 'text', 'family', 'group'}
        for field in ('family', 'group'):
            assert isinstance(row[field], str) and row[field]
        for field in ('passage', 'question', 'text'):
            assert set(row[field]) == {'en', 'es'}
            assert all(isinstance(s, str) and s.strip() for s in row[field].values())
        facts, query, answer = row['facts'], row['query'], row['answer']
        assert isinstance(facts, tuple) and 1 <= len(facts) <= 7
        for event in (*facts, query):
            assert isinstance(event, tuple) and len(event) == 8
            assert all(type(u) is str for u in event)
            concepts.update(event)
        assert query[6] == '' and all(e[6] in ('+', '-') for e in facts)
        assert isinstance(answer, tuple) and 1 <= len(answer) <= 4
        assert all(type(u) is str and u for u in answer)
        assert resolve(facts[::-1], query) == answer
        assert answers.setdefault(answer, row['text']) == row['text']
        concepts.update(answer)
    assert '' in concepts and len(concepts) <= 127
    assert any(len(a) > 1 for a in answers)
    for en, es in (*f.ROOMS, *f.STATUS.values(), *(p for senses in f.SENSES.values() for p in senses)):
        assert answers[en,] == {'en': en, 'es': es}
    for name in f.NAMES:
        assert answers[name,] == {'en': name, 'es': name}
    assert {en for en, _ in (*f.COLORS, *f.OBJECTS)} <= concepts
    assert {'older', 'younger', 'heavier', 'lighter', 'study', 'cook'} <= concepts
    for step in (256, 1000, 4999):
        for row in batch(step):
            assert all(set(event) <= concepts for event in (*row['facts'], row['query'], row['answer']))


def test_world_exclusions_and_grouping(rows):
    people, scenarios = set(), set()
    for _, family, _, _, _, args in s18_bank.worlds():
        if family == 'polarity':
            x, p, n, *others = args
            scenarios.add((frozenset(item[0] for item in (x, *others)), frozenset([p[0], n[0]])))
        else:
            people.add(frozenset(args[:2]))
    groups = {}
    for row in rows:
        facts = row['facts']
        if row['family'] == 'polarity':
            key = frozenset(f'the {e[3]} {e[2]}' for e in facts)
            assert (key, frozenset(e[5] for e in facts)) not in scenarios
        else:
            key = frozenset(name for e in facts for name in (e[1], e[4]) if name)
            assert len(key) == 2 and key <= set(f.NAMES) and key not in people
            for passage in row['passage'].values():
                assert key <= set(re.findall(r'\w+', passage))
                assert not re.search(r'\b(Ana|Eva)\b', passage)
        assert groups.setdefault(key, row['group']) == row['group']


def test_held_uses_and_lexical_positions(rows):
    seen = defaultdict(set)
    positions = defaultdict(set)
    held = {'en': ('watch', 'bank'), 'es': ('vino', 'vela')}
    for row in rows:
        for lang, words in held.items():
            for word in words:
                pattern = rf'\b{word}\b'
                assert not re.search(pattern, row['question'][lang], re.I)
                if re.search(pattern, row['passage'][lang], re.I):
                    assert row['family'] == 'context'
                    seen[word].update(e[7] for e in row['facts'])
        if row['family'] == 'sense':
            a = row['query'][1]
            idx = next(i for i, e in enumerate(row['facts']) if e[1] == a)
            assert row['answer'] == (row['facts'][idx][7],)
            positions[row['answer'][0]].add(idx)
    for word in (*held['en'], *held['es']):
        assert seen[word] == {p[0] for p in f.SENSES[word]}
    for word in ('book', 'study', 'cocina', 'banco'):
        for gloss, _ in f.SENSES[word]:
            assert positions[gloss] == {0, 1}


def test_scoped_exclusive_evidence():
    q = ('at', '', 'pen', 'blue', '', '', '', '')
    yes = (*q[:5], 'the study', '+', '')
    no = (*q[:5], 'the attic', '-', '')
    other = ('at', '', 'pen', 'red', '', 'the study', '-', '')
    missing, conflict = ('not specified',), ('conflicting information',)
    assert resolve((no, other), q) == missing
    for facts in permutations((yes, yes, no, other)):
        assert resolve(facts, q) == ('the study',)
    assert resolve((yes, (*q[:5], 'the study', '-', '')), q) == conflict
    assert resolve((yes, (*q[:5], 'the attic', '+', '')), q) == conflict
    study = ('study', 'Zoe', '', '', '', 'the study', '+', '')
    cook = ('cook', 'Zoe', '', '', '', 'the attic', '+', '')
    assert resolve((cook, study), (*study[:5], '', '', '')) == ('the study',)


def test_direct_roles_comparisons_and_reasons():
    give = ('give', 'Zoe', 'bag', 'black', 'Nora', '', '+', '')
    q = ('give', '', 'bag', 'black', '', '', '', '')
    assert resolve((give,), q) == ('Nora',)
    for pred, inverse in [('older', 'younger'), ('heavier', 'lighter')]:
        first = (pred, 'Zoe', '', '', 'Nora', '', '+', '')
        second = (pred, 'Nora', '', '', 'Elisa', '', '+', '')
        assert resolve((first,), (inverse, 'Nora', '', '', 'Zoe', '', '', '')) == ('Nora',)
        assert resolve((first, second), (pred, 'Zoe', '', '', 'Elisa', '', '', '')) == ('not specified',)
    fact = ('do', 'Zoe', 'draw', '', '', '', '+', 'for fun')
    for q, answer in [('action', ('draw',)), ('reason', ('for fun',)), ('both', ('draw', 'for fun'))]:
        assert resolve((fact,), (q, 'Zoe', '', '', '', '', '', '')) == answer
