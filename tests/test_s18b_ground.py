from collections import Counter

import pytest

from scripts.s18_frames import SENSES
from scripts.s18b_data import batch, resolve
from scripts.s18b_ground import grounded

pytestmark = pytest.mark.unit


WORDS = ('book', 'study', 'cocina', 'banco')


def test_grounded_preserves_batch_and_bindings():
    for step in range(16):
        original, rows = batch(step), grounded(step)
        assert len(original) == len(rows) == 16
        assert rows == grounded(step)
        (before, note), = ((a, b) for a, b in zip(original, rows) if a != b)
        assert before.keys() == note.keys()
        assert before['family'] == 'sense' and note['family'] == 'note'
        for key in ('group', 'answer', 'text'):
            assert note[key] == before[key]
        assert note['facts'] == tuple(('note', *fact[1:]) for fact in before['facts'])
        assert note['query'] == ('note', *before['query'][1:])
        assert resolve(note['facts'], note['query']) == note['answer']
        a = note['query'][1]
        assert note['question'] == {'en': f'What fits the clue by {a}?',
                                    'es': f'¿Qué corresponde a la pista de {a}?'}
        for lang, stem in [('en', 'wrote a clue: '), ('es', 'escribió una pista: ')]:
            lines = note['passage'][lang].removesuffix('.').split('. ')
            assert len(lines) == 2
            for fact, line in zip(note['facts'], lines):
                assert line.startswith(f'{fact[1]} {stem}')
                assert resolve(note['facts'], ('note', fact[1], *note['query'][2:])) == (fact[-1],)
            assert not any(word in note['passage'][lang].lower() for word in WORDS)
            assert note['text'][lang] not in note['passage'][lang]


def test_four_step_balance_and_positive_coverage():
    glosses = {en: es for word in WORDS for en, es in SENSES[word]}
    surfaces = {'en': {}, 'es': {}}
    answers = set()
    for start in range(0, 64, 4):
        counts = Counter()
        for step in range(start, start + 4):
            for before, row in zip(batch(step), grounded(step)):
                if before['family'] != 'sense':
                    continue
                family = row['family']
                answers.add((family, *row['answer']))
                for fact in row['facts']:
                    counts[family, fact[-1]] += 1
                    assert fact[-2] == '+'
                if family == 'note':
                    for lang, mapping in surfaces.items():
                        lines = row['passage'][lang].removesuffix('.').split('. ')
                        for fact, line in zip(row['facts'], lines):
                            clue = line.split(': ')[1]
                            assert mapping.setdefault(fact[-1], clue) == clue
        assert counts == Counter((family, en) for family in ('sense', 'note') for en in glosses)
    assert answers == set(counts)
    for lang, mapping in surfaces.items():
        assert len(set(mapping.values())) == 8
        for en, clue in mapping.items():
            assert (en if lang == 'en' else glosses[en]) not in clue
