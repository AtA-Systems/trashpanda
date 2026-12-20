"""Controlled 17D QA: four independent text rows, no structured inference inputs."""
from functools import lru_cache
import re
import unicodedata

import torch
from trashpanda.cognition.language import TextDecoder, Tokenizer

if __package__:
    from . import s17vc_text as vc
else:
    import s17vc_text as vc


_SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>']
_EXTRA = {
    'en': ('The passage does not specify.', 'The passage gives conflicting information.'),
    'es': ('El texto no lo especifica.', 'El texto da información contradictoria.'),
}


def surface(example, lang: str) -> tuple[str, str]:
    facts, query, frame = example
    text = vc.render(facts, query, lang, frame)
    passage, _, question = text.rpartition(' . ')
    return passage.replace(' .', '.') + '.', question.replace('¿ ', '¿').replace(' ?', '?')


def _words(text: str) -> list[str]:
    return re.findall(r'\w+|[^\w\s]', unicodedata.normalize('NFC', text).casefold())


@lru_cache(maxsize=2)
def source_tokenizer(lang: str) -> Tokenizer:
    words = {word for item in vc.vocab(lang)[4:] for word in _words(item)}
    return Tokenizer(_SPECIAL + sorted(words))


def _rows(passage: str, question: str) -> list[str]:
    parts = passage.strip().split('.')
    if (len(parts) != 4 or parts[-1] or not all(s.strip() for s in parts[:3])
            or '?' in passage or '¿' in passage):
        raise ValueError('Expected exactly three period-terminated sentences')
    if not re.fullmatch(r'\s*¿?\s*[^.¿?\s][^.¿?]*\?\s*', question):
        raise ValueError('Expected one question ending in ?')
    return [*(s + '.' for s in parts[:3]), question]


def _encode(pairs, lang: str) -> torch.Tensor:
    tokenizer = source_tokenizer(lang)
    rows = []
    for passage, question in pairs:
        for text in _rows(passage, question):
            words = _words(text)
            if len(words) + 2 > 24:
                raise ValueError('Source row too long for 24 tokens')
            try:
                ids = [tokenizer.ids[word] for word in words]
            except KeyError as exc:
                raise ValueError(f'Unknown source token: {exc}') from exc
            rows.append([tokenizer.BOS, *ids, tokenizer.EOS] + [tokenizer.PAD] * (22 - len(ids)))
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 4, 24)


def raw_tokens(passage: str, question: str, lang: str) -> torch.Tensor:
    return _encode([(passage, question)], lang)


def input_tokens(examples, lang: str) -> torch.Tensor:
    return _encode((surface(example, lang) for example in examples), lang)


def answer(code: int, lang: str) -> str:
    if 0 <= code < len(vc.ROOMS):
        return vc.answer(code, lang)
    if code not in (8, 9) or lang not in _EXTRA:
        raise ValueError('Unknown answer code or language')
    return _EXTRA[lang][code - 8]


@lru_cache(maxsize=2)
def output_tokenizer(lang: str) -> Tokenizer:
    words = {word for code in range(10) for word in answer(code, lang).split()}
    return Tokenizer(_SPECIAL + sorted(words))


def answer_tokens(codes: list[int], lang: str) -> torch.Tensor:
    tokenizer = output_tokenizer(lang)
    width = TextDecoder.MAX_OUTPUT + 1
    if not codes:
        return torch.empty((0, width), dtype=torch.long)
    tokens = tokenizer.batch([answer(code, lang) for code in codes])
    if tokens.size(1) > width or (tokens == tokenizer.UNK).any():
        raise ValueError('Answer exceeds decoder budget or vocabulary')
    return torch.nn.functional.pad(tokens, (0, width - tokens.size(1)), value=tokenizer.PAD)
