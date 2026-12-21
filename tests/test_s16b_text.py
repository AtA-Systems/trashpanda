"""16B grammar checks on synthetic draws only; no study stream or checkpoints."""
import random
import re
from pathlib import Path

import pytest

from trashpanda.cognition import tasks
from trashpanda.cognition.language import Tokenizer

pytestmark = pytest.mark.unit
TRAIN = ('C', 'N0', 'N1', 'N2')
HELD = ('VQ', 'VF', 'PQ', 'PF')
IDS = re.compile(r'\b[elv][0-7]\b')


@pytest.fixture
def grammar(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16_data
    import s16b_text
    return s16_data, s16b_text


def parts(text, task):
    count = len(task.get('edges') or task['instructions'])
    *facts, query = text.split(' . ', count)
    assert len(facts) == count
    return facts, query


def check_roles(task, family, text):
    # Independent of the named slots used by the grammar. In particular, a
    # transposed edge shared by the renderer and parser must still fail.
    facts, query = parts(text, task)
    base = 'N0' if family in ('VQ', 'PQ') else family
    if task['family'] == 'graph':
        order = {'N0': (1, 0, 2), 'N1': (0, 1, 2), 'N2': (0, 1, 2),
                 'VF': (0, 2, 1), 'PF': (1, 0, 2)}[base]
        rows = task['edges']
        labels, start = task['labels'], task['start']
        expected = [*labels, start] if family in ('N1', 'PF') else [start, *labels]
    else:
        order = (1, 2) if base in ('N0', 'N2') else (2, 1)
        rows = task['instructions']
        expected = [task['target']]
    assert IDS.findall(query) == expected
    assert [IDS.findall(s) for s in facts] == [[row[i] for i in order] for row in rows]


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_paired_roundtrip_and_coverage(grammar, lang):
    data, bank = grammar
    rng = random.Random(160142)
    tokenizer = Tokenizer(bank.vocab(lang))
    training, held = set(), set()
    lengths = []
    for group in data.GROUPS:
        for _ in range(16):
            pair = data.draw(rng, group)
            for family in TRAIN + HELD:
                texts = [bank.render(t, lang, family) for t in pair]
                assert texts[0] != texts[1]
                assert [bank.parse(s, lang) for s in texts] == pair
                if family == 'C':
                    assert texts == [tasks.render(t, lang, 0) for t in pair]
                else:
                    assert parts(texts[0], pair[0])[0] == parts(texts[1], pair[1])[0]
                    for t, s in zip(pair, texts):
                        check_roles(t, family, s)
                for s in texts:
                    assert s == ' '.join(s.lower().split())
                    assert all(re.fullmatch(r'\w+|[.,;¿?]', w) for w in s.split())
                    lengths.append(len(s.split()) + 2)
                tokens = tokenizer.batch(texts)
                assert tokens.shape[1] == max(lengths[-2:]) <= Tokenizer.MAX_LENGTH
                assert Tokenizer.UNK not in tokens
                (training if family in TRAIN else held).update(tokens.flatten().tolist())
    assert held <= training
    assert training - {Tokenizer.PAD, Tokenizer.BOS, Tokenizer.EOS} == set(range(4, len(tokenizer.words)))
    assert (min(lengths), max(lengths)) == (15, 69 if lang == 'en' else 74)


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_held_syntax(grammar, lang):
    data, bank = grammar
    rng = random.Random(17)
    for group in data.GROUPS:
        task = data.draw(rng, group)[0]
        forms = {f: IDS.sub('#', bank.render(task, lang, f)) for f in TRAIN + HELD}
        assert len(set(forms.values())) == len(forms)
        natural = {f: parts(s, task) for f, s in forms.items() if f != 'C'}
        assert len({q for _, q in natural.values()}) == len(natural)
        for f in ('VQ', 'PQ'):
            assert natural[f][0] == natural['N0'][0]
        assert len({natural[f][0][0] for f in ('N0', 'N1', 'N2', 'VF', 'PF')}) == 5


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_parse_rejects_mixed_grammar_and_wrong_types(grammar, lang):
    data, bank = grammar
    task = data.draw(random.Random(42), 'early')[0]
    facts, _ = parts(bank.render(task, lang, 'VF'), task)
    _, question = parts(bank.render(task, lang, 'PQ'), task)
    with pytest.raises(ValueError):
        bank.parse(' . '.join([*facts, question]), lang)
    with pytest.raises(ValueError):
        bank.parse(bank.render(task, lang, 'PF').replace(task['start'], 'v0'), lang)
