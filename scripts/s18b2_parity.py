"""CPU-only tokenizer smoke test: python -m scripts.s18b2_parity.

Handwritten pilot inputs only. Never use as training or evaluation material.
No world generation, graph certification or panel access.
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .s18b_prepare import LANGS, digest, encode_text, source

STREAM = Path('prepared/s18b-v2/stream.pt')
MANIFEST = '64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8'
TOKENIZER = 'ced25144705d3b1c3734936c2861cb5d662f664c9b57a7bbd942a2c97c897cbc'
FAMILIES = ('location', 'transfer', 'pos', 'same_pos', 'combined')

# (original passage, changed passage, shared question)
PILOT = {
    ('location', 'en'): (
        'The red cup is in the attic, not in the garage. The blue bag is in the garage, not in the attic.',
        'The red cup is in the garage, not in the attic. The blue bag is in the attic, not in the garage.',
        'Where is the red cup?'),
    ('location', 'es'): (
        'La taza roja está en el ático, no en el garaje. La bolsa azul está en el garaje, no en el ático.',
        'La taza roja está en el garaje, no en el ático. La bolsa azul está en el ático, no en el garaje.',
        '¿Dónde está la taza roja?'),
    ('transfer', 'en'): (
        'Alba gave the green scarf to Inés. Inés gave the white ball to Alba.',
        'Inés gave the green scarf to Alba. Alba gave the white ball to Inés.',
        'Who received the white ball?'),
    ('transfer', 'es'): (
        'Alba le dio la bufanda verde a Inés. Inés le dio la pelota blanca a Alba.',
        'Inés le dio la bufanda verde a Alba. Alba le dio la pelota blanca a Inés.',
        '¿Quién recibió la pelota blanca?'),
    ('pos', 'en'): (
        'Nora will book a flight. Clara opened a book. Vera will book a table.',
        'Clara will book a flight. Nora opened a book. Vera will book a table.',
        'What does book mean in the sentence about Nora?'),
    ('pos', 'es'): (
        'Nora cocina arroz. Clara limpia la cocina. Vera cocina pescado.',
        'Clara cocina arroz. Nora limpia la cocina. Vera cocina pescado.',
        '¿Qué significa cocina en la frase sobre Nora?'),
    ('same_pos', 'en'): (
        'Elena furnished her study. Sara published a study. Julia painted her study.',
        'Sara furnished her study. Elena published a study. Julia painted her study.',
        'What does study mean in the sentence about Sara?'),
    ('same_pos', 'es'): (
        'Elena se sentó en un banco. Sara pidió un préstamo al banco. Julia pintó un banco de madera.',
        'Sara se sentó en un banco. Elena pidió un préstamo al banco. Julia pintó un banco de madera.',
        '¿Qué significa banco en la frase sobre Sara?'),
    ('combined', 'en'): (
        'Marta will study in the bedroom, not in the basement. Diana will study in the basement, not in the bedroom.',
        'Marta will study in the basement, not in the bedroom. Diana will study in the bedroom, not in the basement.',
        'Where will Marta study?'),
    ('combined', 'es'): (
        'Marta va a cocinar en la cocina, no en el comedor. Diana va a cocinar en el comedor, no en la cocina.',
        'Marta va a cocinar en el comedor, no en la cocina. Diana va a cocinar en la cocina, no en el comedor.',
        '¿Dónde va a cocinar Marta?'),
}


def load_tokenizer():
    pack = torch.load(STREAM, map_location='cpu', weights_only=True, mmap=True)
    manifest = json.dumps(pack['manifest'], indent=2, sort_keys=True) + '\n'
    if digest(manifest.encode()) != MANIFEST or digest(pack['tokenizer'].encode()) != TOKENIZER:
        raise ValueError('unexpected v2 manifest or tokenizer')
    return Tokenizer.from_str(pack['tokenizer'])


def check_pair(tokenizer, passage, question, changed_passage, changed_question):
    """Require a nontrivial permutation; lengths include BOS and EOS."""
    if question != changed_question:
        raise ValueError('questions differ')
    left, right = source(passage).split(), source(changed_passage).split()
    if left == right:
        raise ValueError('unchanged normalized passage')
    if Counter(left) != Counter(right):
        raise ValueError('normalized passage bags differ')
    # encode_text also enforces reversibility, reserved IDs and the 160-ID cap.
    a, b, q, r = [encode_text(tokenizer, text) for text in
                  (passage, changed_passage, question, changed_question)]
    if q != r:
        raise ValueError('post-BPE questions differ')
    if a == b or Counter(a) != Counter(b):
        raise ValueError('post-BPE passages are not distinct permutations')
    return {'passage_tokens': len(a), 'question_tokens': len(q)}


def receipt():
    tokenizer = load_tokenizer()
    expected = list(product(FAMILIES, LANGS))
    if set(PILOT) != set(expected):
        raise ValueError('unexpected pilot coverage')
    pairs, failures = {}, {}
    for family, lang in expected:
        p, changed, q = PILOT[family, lang]
        key = f'{family}/{lang}'
        try:
            pairs[key] = check_pair(tokenizer, p, q, changed, q)
        except ValueError as exc:
            failures[key] = str(exc)
    return dict(scope='pilot-only', tokenizer_sha256=TOKENIZER, pairs=pairs,
                failures=failures, ok=not failures)


if __name__ == '__main__':
    result = receipt()
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(int(not result['ok']))
