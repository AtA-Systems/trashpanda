import unicodedata

import pytest
torch = pytest.importorskip('torch')

from scripts import s17d_data as data, s17d_text as text, s17vc_text as vc
from trashpanda.cognition.language import TextDecoder, Tokenizer

pytestmark = pytest.mark.unit


def example(obj=0, frame=0):
    return ((obj, 0, 0), (1, 1, 2), (88, 2, 3)), (obj, 0), frame


@pytest.mark.parametrize('lang,first,question', [
    ('en', 'The red glass is in the kitchen.', 'Where is the red glass?'),
    ('es', 'El vaso rojo está en la cocina.', '¿Dónde está el vaso rojo?'),
])
def test_natural_surface_and_normalization(lang, first, question):
    passage, q = text.surface(example(), lang)
    assert passage.startswith(first + ' ') and passage.count('.') == 3
    assert ' .' not in passage and q == question
    p = unicodedata.normalize('NFD', passage.upper().replace(' ', '\t\n').replace('.', ' .'))
    q = unicodedata.normalize('NFD', q.upper().replace('¿', '¿ ').replace('?', ' ?'))
    assert torch.equal(text.raw_tokens(p, q, lang), text.input_tokens([example()], lang))


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_source_inventory_and_independent_rows(lang):
    items = []
    for i in range(len(vc.OBJECTS)):
        for frame in range(4):
            color = (i // 2) % len(vc.COLORS)
            items.append((((i, color, i % 8),) * 3, (i, color), frame))
    tokens = text.input_tokens(items, lang)
    assert tokens.shape == (len(items), 4, 24) and tokens.dtype == torch.long
    assert not (tokens == Tokenizer.UNK).any()
    assert (tokens[:, :, 0] == Tokenizer.BOS).all()
    assert ((tokens == Tokenizer.EOS).sum(-1) == 1).all()
    for item, row in zip(items, tokens):
        assert torch.equal(text.raw_tokens(*text.surface(item, lang), lang), row[None])
    a = example()
    facts, _, frame = a
    b = facts, (2, 3), frame
    x, y = text.input_tokens([a, b], lang)
    assert torch.equal(x[:3], y[:3]) and not torch.equal(x[3], y[3])


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_batch_and_validation_panels(lang):
    items = data.batch(0)
    for worlds in data.panels()['val'].values():
        for group in worlds:
            items.extend(group)
    tokens = text.input_tokens(items, lang)
    assert tokens.shape == (len(items), 4, 24)
    assert not (tokens == Tokenizer.UNK).any()
    for item, row in zip(items, tokens):
        assert torch.equal(text.raw_tokens(*text.surface(item, lang), lang), row[None])


def test_reject_invalid_raw_text():
    p, q = text.surface(example(), 'en')
    for bad in [p.split('.', 1)[1], p + ' The cup.', p[:-1], 'The cup.. The glass.',
                'unknown ' + p, 'the ' * 24 + p, '<pad> ' + p]:
        with pytest.raises(ValueError):
            text.raw_tokens(bad, q, 'en')
    for bad in ['', q + q, 'the ' * 24 + q, 'unknown ' + q, q + '!']:
        with pytest.raises(ValueError):
            text.raw_tokens(p, bad, 'en')


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_answers_round_trip(lang):
    tok = text.output_tokenizer(lang)
    tokens = text.answer_tokens(list(range(10)), lang)
    assert tokens.shape == (10, TextDecoder.MAX_OUTPUT + 1) == (10, 9)
    assert tokens.dtype == torch.long and not (tokens == tok.UNK).any()
    assert len({text.answer(i, lang) for i in range(10)}) == 10
    for code, row in enumerate(tokens.tolist()):
        end = row.index(tok.EOS)
        assert row[0] == tok.BOS and all(t == tok.PAD for t in row[end + 1:])
        words = [tok.words[t] for t in row[1:end]]
        assert words[-1].endswith('.') and words[-1] != '.'
        assert ' '.join(words) == text.answer(code, lang)
        if code < 8:
            assert text.answer(code, lang) == vc.answer(code, lang)
    for code in [-1, 10]:
        with pytest.raises(ValueError):
            text.answer(code, lang)
