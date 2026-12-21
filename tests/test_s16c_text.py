"""Synthetic checks for 16C; no scores, checkpoints or fitted modules."""
import random
from pathlib import Path

import pytest
import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.language import Tokenizer

pytestmark = pytest.mark.unit


@pytest.fixture
def text(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16c_text
    return s16c_text


@pytest.mark.parametrize('lang,frames', [
    ('en', ('The destination is {}.', 'The value is {}.', 'You arrive at {}.',
            'The value you want is {}.', 'Your final destination is {}.', 'The answer is {}.')),
    ('es', ('El destino es {}.', 'El valor es {}.', 'Llegas a {}.',
            'El valor que buscas es {}.', 'Tu destino final es {}.', 'La respuesta es {}.')),
])
def test_targets(text, lang, frames):
    tok = text.tokenizer(lang)
    assert isinstance(tok, Tokenizer) and len(tok.words) == 35
    examples = [(style, symbol) for style in 'CNR' for symbol in text.SYMBOLS]
    rows = text.tokens(lang, examples)
    assert rows.shape == (48, 9) and rows.dtype == torch.long
    assert text.tokens(lang, []).shape == (0, 9)
    assert torch.equal(text.tokens(lang, examples[:1]), rows[:1])
    starts = {'N': tok.BOS, 'C': tok.ids['<C>'], 'R': tok.ids['<R>']}
    for i, ((style, symbol), row) in enumerate(zip(examples, rows.tolist())):
        expected = frames[i // 8].format(symbol)
        assert text.render(lang, style, symbol) == expected
        assert row[0] == starts[style]
        end = row.index(tok.EOS)
        assert [tok.words[j] for j in row[1:end]] == expected[:-1].split() + ['.']
        assert row[end + 1:] == [tok.PAD] * (8 - end)
    trained = set(text.tokens(lang, text.EXAMPLES).flatten().tolist())
    assert trained == set(range(35)) - {tok.UNK}
    with pytest.raises(ValueError):
        text.render(lang, 'N', 'stored')


def test_training_order(text):
    symbols = tuple(f'{kind}{i}' for kind in 'ev' for i in range(8))
    seen = 'e0 e2 e4 e6 v1 v3 v5 v7'.split()
    assert text.SYMBOLS == symbols
    assert isinstance(text.R_SEEN, frozenset) and text.R_SEEN == set(seen)
    examples = [(style, s) for style in 'CN' for s in symbols] + [('R', s) for s in seen]
    assert text.EXAMPLES == tuple(examples)
    for block in range(200):
        expected = examples * 2
        random.Random(160242 + block).shuffle(expected)
        for i in range(5):
            assert text.batch(5 * block + i) == expected[16 * i:16 * (i + 1)]
    with pytest.raises(ValueError):
        text.batch(-1)


def test_fresh_paired_worlds(text):
    import s16b_data
    validation, test, blocked = text.panels()
    seen = s16b_data.panels()[2]
    assert len(seen) == 1280
    rng = random.Random(160242)
    for panel, count in ((validation, 32), (test, 128)):
        assert tuple(panel) == ('one', 'early', 'late', 'variables')
        for group, pairs in panel.items():
            assert len(pairs) == count
            for pair in pairs:
                candidate = s16b_data.draw(rng, group)
                while s16b_data.facts(candidate) in seen:
                    candidate = s16b_data.draw(rng, group)
                assert pair == candidate
                seen.add(s16b_data.facts(pair))
                a, b = pair
                answers = {tasks.execute(t)[0] for t in pair}
                assert len(answers) == 2
                assert answers <= set(tasks.VALUES if group == 'variables' else tasks.ENTITIES)
                assert s16b_data.facts([a]) == s16b_data.facts([b])
    assert blocked == seen and len(blocked) == 1920
