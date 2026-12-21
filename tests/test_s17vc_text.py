"""Synthetic checks only: no corpus, model, or run artifacts required."""
from itertools import product

import pytest

from scripts.s17vc_text import COLORS, OBJECTS, ROOMS, answer, render, vocab
from trashpanda.cognition.language import Tokenizer

pytestmark = pytest.mark.unit


def test_inventory():
    assert (len(OBJECTS), len(COLORS), len(ROOMS)) == (128, 8, 8)
    for half in (OBJECTS[:64], OBJECTS[64:]):
        assert [gender for _, _, gender in half] == ['m', 'f'] * 32
    for inventory in (OBJECTS, COLORS, ROOMS):
        for column in zip(*inventory):
            assert all(word.islower() and word == ' '.join(word.split()) for word in column)
        for column in (0, 1):
            assert len({row[column] for row in inventory}) == len(inventory)
    assert len({female for _, _, female in COLORS}) == 8
    assert all(en.startswith('the ') and es.startswith(('la ', 'el ')) for en, es in ROOMS)


def test_order_agreement_and_unmatched_query():
    facts = ((1, 0, 0), (0, 3, 3), (1, 1, 2))
    query = (2, 5)
    assert render(facts, query, 'en') == (
        'The red cup is in the kitchen . The yellow glass is in the living room . '
        'The blue cup is in the bathroom . Where is the white plate ?')
    assert render(facts, query, 'es') == (
        'La taza roja está en la cocina . El vaso amarillo está en la sala de estar . '
        'La taza azul está en el baño . ¿ Dónde está el plato blanco ?')
    assert answer(3, 'en') == 'The living room.'
    assert answer(3, 'es') == 'La sala de estar.'


@pytest.mark.parametrize('lang', ['en', 'es'])
def test_frame_cross_and_full_vocabulary(lang):
    tokenizer = Tokenizer(vocab(lang))
    seen = set()
    for room in range(8):
        text = answer(room, lang)
        seen.update(text.split())
        assert Tokenizer.UNK not in tokenizer.batch([text]).tolist()[0]
    for obj, color in product(range(128), range(8)):
        room = (obj + color) % 8
        facts = ((obj, color, room), ((obj + 1) % 128, color, 3), (1, 0, 0))
        texts = [render(facts, (obj, color), lang, frame) for frame in range(4)]
        for text in texts[:2]:
            seen.update(text.split())
        parts = [text.rsplit(' . ', 1) for text in texts]
        (s0, q0), (s1, q1), *held = parts
        assert s0 != s1 and q0 != q1
        assert held == [[s0, q1], [s1, q0]]
        assert all(text.count(' . ') == 3 and text.endswith(' ?') for text in texts)
        tokens = tokenizer.batch(texts)
        assert tokens.shape[1] <= Tokenizer.MAX_LENGTH
        assert not (tokens == Tokenizer.UNK).any()
    assert set(tokenizer.words[4:]) == seen
