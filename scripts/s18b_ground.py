"""Training-only clue supervision for meanings lost when sense rows are removed."""
from . import s18b_data
from .s18_frames import SENSES


# Alternate the selected member of each recurring pair, independent of row shuffle.
_ROTATION = ('book', 'cocina', 'study', 'banco')
_CLUES = {
    'reserve': ('arrange in advance to hold a table', 'pedir que guarden una mesa con antelación'),
    'a publication': ('a printed work with bound pages', 'una obra impresa con páginas encuadernadas'),
    'a private office': ('a room for one person to work in', 'un cuarto para trabajar a solas'),
    'research': ('a systematic inquiry into a topic', 'un análisis sistemático de un tema'),
    'prepares food': ('makes a meal from ingredients', 'elabora un plato con ingredientes'),
    'a kitchen': ('a room with a stove and a sink', 'un cuarto con fogones y fregadero'),
    'a bench': ('a long seat for several people', 'un mueble largo para sentarse varias personas'),
    'a financial institution': ('a firm that holds savings and lends money',
                                'una empresa que guarda ahorros y presta dinero'),
}


def _note(row):
    facts = tuple(('note', *fact[1:]) for fact in row['facts'])
    query = ('note', *row['query'][1:])
    a = query[1]
    passage = {
        'en': ' '.join(f'{fact[1]} wrote a clue: {_CLUES[fact[-1]][0]}.' for fact in facts),
        'es': ' '.join(f'{fact[1]} escribió una pista: {_CLUES[fact[-1]][1]}.' for fact in facts),
    }
    question = {'en': f'What fits the clue by {a}?', 'es': f'¿Qué corresponde a la pista de {a}?'}
    return dict(row, family='note', facts=facts, query=query, passage=passage, question=question)


def grounded(step: int) -> list[dict]:
    """Replace one sense row in place in the batch order, preserving both bindings."""
    rows = s18b_data.batch(step)
    word = _ROTATION[step % len(_ROTATION)]
    meanings = {en for en, _ in SENSES[word]}
    index, = (i for i, row in enumerate(rows) if row['family'] == 'sense'
              and {fact[-1] for fact in row['facts']} == meanings)
    rows[index] = _note(rows[index])
    return rows
