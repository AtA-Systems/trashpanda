"""16C decoder-local targets, balanced training order and fresh paired worlds."""
import random
from functools import cache

import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.language import Tokenizer

import s16b_data

SEED = 160242
SYMBOLS = tasks.ENTITIES + tasks.VALUES
R_SEEN = frozenset('e0 e2 e4 e6 v1 v3 v5 v7'.split())
EXAMPLES = tuple((style, symbol) for style in ('C', 'N', 'R') for symbol in SYMBOLS
                 if style != 'R' or symbol in R_SEEN)

_PREFIX = {
    'en': {
        'C': {'e': 'The destination is', 'v': 'The value is'},
        'N': {'e': 'You arrive at', 'v': 'The value you want is'},
        'R': {'e': 'Your final destination is', 'v': 'The answer is'},
    },
    'es': {
        'C': {'e': 'El destino es', 'v': 'El valor es'},
        'N': {'e': 'Llegas a', 'v': 'El valor que buscas es'},
        'R': {'e': 'Tu destino final es', 'v': 'La respuesta es'},
    },
}


def render(lang, style, symbol) -> str:
    if symbol not in SYMBOLS or lang not in _PREFIX or style not in _PREFIX[lang]:
        raise ValueError(f'Invalid target: {lang}, {style}, {symbol}')
    return f'{_PREFIX[lang][style][symbol[0]]} {symbol}.'


def _words(lang, style, symbol):
    return [*render(lang, style, symbol)[:-1].split(), '.']


@cache
def tokenizer(lang) -> Tokenizer:
    words = {word for example in EXAMPLES for word in _words(lang, *example)}
    return Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', '<C>', '<R>', *sorted(words)])


def tokens(lang, examples):
    """One local start plus eight output positions, even for short batches."""
    tok = tokenizer(lang)
    rows = []
    for style, symbol in examples:
        words = _words(lang, style, symbol)
        start = tok.BOS if style == 'N' else tok.ids[f'<{style}>']
        row = [start, *(tok.ids[w] for w in words), tok.EOS]
        if len(row) > 9:
            raise ValueError('Target exceeds eight output tokens')
        rows.append(row + [tok.PAD] * (9 - len(row)))
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 9)


def batch(step):
    if step < 0:
        raise ValueError('step must be nonnegative')
    block, offset = divmod(step, 5)
    rows = list(EXAMPLES) * 2
    random.Random(SEED + block).shuffle(rows)
    return rows[16 * offset:16 * (offset + 1)]


def panels():
    blocked = s16b_data.panels()[2]
    rng = random.Random(SEED)

    def panel(count):
        groups = {}
        for group in s16b_data.GROUPS:
            pairs = [s16b_data._fresh(rng, group, blocked) for _ in range(count)]
            for a, b in pairs:
                if tasks.execute(a)[0] == tasks.execute(b)[0]:
                    raise ValueError(f'Paired answers coincide in {group}')
            groups[group] = pairs
        return groups

    validation = panel(32)
    test = panel(128)
    return validation, test, blocked
