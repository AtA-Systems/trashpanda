"""Paired 18B training examples; no panel rendering, I/O, model or scorer.

Events project just the relevant semantics (not tense or incidental modifiers).
Fields: predicate, agent, theme, color, recipient, place, polarity, value.
The predicate selects the requested role; there is no answer placeholder.
One lexical occurrence per person, one snapshot, exclusive rooms, direct
comparisons only. Context facts still supervise held meanings indirectly.
"""
from itertools import combinations, product
from random import Random

from . import s18_bank as bank
from . import s18_frames as f


_INVERSE = {'older': 'younger', 'younger': 'older', 'heavier': 'lighter', 'lighter': 'heavier'}
_ACTIONS = {'read': 'leer', 'draw': 'dibujar'}
_REASONS = {'for fun': 'por diversión', 'for practice': 'para practicar'}
_ES = dict([*f.ROOMS, *f.STATUS.values(), *f.OBJECTS, *f.COLORS,
            *[pair for senses in f.SENSES.values() for pair in senses]],
           **_ACTIONS, **_REASONS)


def _event(predicate, agent='', theme='', color='', recipient='', place='', polarity='', value=''):
    return predicate, agent, theme, color, recipient, place, polarity, value


def resolve(facts, query):
    """Direct evidence oracle, not for primary inference. No closed-world guessing.

    at(noun,color), study/cook(person) -> room; give(noun,color) -> recipient;
    sense/note(person) -> gloss; context(day) -> person; comparison(a,b) ->
    person; action/reason/both(person) project theme/value/both of do facts.
    Ignore unrelated assertions, blanks and unknown predicates. Negatives only
    exclude; duplicate support counts once. Conflict is scoped to the projection.
    """
    q, who, obj, color, other, _, _, _ = query
    yes, no = set(), set()
    for pred, a, x, c, b, room, sign, value in facts:
        if pred == q and q in ('at', 'give') and (x, c) == (obj, color):
            answer = (room if q == 'at' else b,)
        elif pred == q and q in ('study', 'cook') and a == who:
            answer = (room,)
        elif pred == q and q in ('sense', 'note') and a == who:
            answer = (value,)
        elif pred == q == 'context' and x == obj:
            answer = (a,)
        elif q in _INVERSE and pred in (q, _INVERSE[q]) and {a, b} == {who, other}:
            answer = (a if pred == q else b,)
        elif pred == 'do' and a == who and q in ('action', 'reason', 'both'):
            answer = {'action': (x,), 'reason': (value,), 'both': (x, value)}[q]
        else:
            continue
        if all(answer) and sign in ('+', '-'):
            (yes if sign == '+' else no).add(answer)
    if not yes:
        return (f.STATUS['missing'][0],)
    if len(yes) > 1 or yes & no:
        return (f.STATUS['conflict'][0],)
    return next(iter(yes))


def _reserve():
    people, locations = set(), set()
    for _, family, _, _, _, args in bank.worlds():
        if family != 'polarity':
            people.add(frozenset(args[:2]))
        else:
            x, p, n, *others = args
            # Even exclude any one item with the same room pair in a larger scene.
            locations.update((item[0], frozenset((p[0], n[0]))) for item in (x, *others))
    return [pair for pair in combinations(f.NAMES, 2) if frozenset(pair) not in people], locations


_PAIRS, _RESERVED = _reserve()
_ITEMS = list(product(dict(f.OBJECTS), dict(f.COLORS)))
_ROOMS = list(dict(f.ROOMS))


def _item(x, c):
    return f'the {c} {x}', f'la {_ES[x]} {_ES[c]}'


def _pair(r):
    return r.sample(r.choice(_PAIRS), 2)


def _row(r, family, lines, query, question):
    # Group conservatively across all tasks sharing a pair. Location groups
    # ignore rooms, polarity, queried object and permutations of the same items.
    if family == 'polarity':
        items = {_item(event[2], event[3])[0] for event, *_ in lines}
        group = 'items:' + '|'.join(sorted(items))
    else:
        names = {name for event, *_ in lines for name in (event[1], event[4]) if name}
        group = 'people:' + '|'.join(sorted(names))
    r.shuffle(lines)
    facts = tuple(event for event, *_ in lines)
    answer = resolve(facts, query)
    passage = {lang: ' '.join(line[i] for line in lines)
               for i, lang in enumerate(('en', 'es'), 1)}
    text = {'en': ' '.join(answer), 'es': ' '.join(_ES.get(u, u) for u in answer)}
    return dict(family=family, passage=passage, question=dict(zip(('en', 'es'), question)),
                facts=facts, query=query, answer=answer, text=text, group=group)


def _location(r, broad):
    p, n = r.sample(_ROOMS, 2)
    while True:
        items = r.sample(_ITEMS, 3 if broad else 1)
        if not any((_item(*item)[0], frozenset((p, n))) in _RESERVED for item in items):
            break
    lines = []
    for i, (x, c) in enumerate(items):
        en, es = _item(x, c)
        a, b = r.sample([p, n], 2)
        evidence = [(a, '+'), (b, '-')]
        if i == 1:
            evidence = [(a, '-'), (b, '-')]
        if i == 2:
            evidence = [(a, '+'), r.choice([(a, '-'), (b, '+')])]
        for room, sign in evidence:
            neg = sign == '-'
            fact = _event('at', theme=x, color=c, place=room, polarity=sign)
            lines.append((fact, f"At present, {en} is {'not ' if neg else ''}in {room}.",
                          f"En este momento, {es} {'no ' if neg else ''}está en {_ES[room]}."))
    x, c = r.choice(items)
    en, es = _item(x, c)
    return _row(r, 'polarity', lines, _event('at', theme=x, color=c),
                (f'Which room contains {en}?', f'¿En qué cuarto está {es}?'))


def _transfer(r, double):
    a, b = _pair(r)
    items = r.sample(_ITEMS, 2 if double else 1)
    lines = []
    for x, c in items:
        en, es = _item(x, c)
        fact = _event('give', a, x, c, b, polarity='+')
        words = r.choice([(f'{a} passed {en} to {b}.', f'{a} le pasó {es} a {b}.'),
                          (f'{en.capitalize()} was given to {b} by {a}.',
                           f'{es.capitalize()} fue dada a {b} por {a}.'),
                          (f'{b} got {en} from {a} at noon.', f'{b} recibió {es} de {a} al mediodía.')])
        lines.append((fact, *words))
        a, b = b, a
    x, c = r.choice(items)
    en, es = _item(x, c)
    return _row(r, 'roles', lines, _event('give', theme=x, color=c),
                (f'Who took possession of {en}?', f'¿Quién obtuvo {es}?'))


def _activity(r, verb):
    pair = _pair(r)
    p, n = r.sample(_ROOMS, 2)
    es = {'study': 'estudiar', 'cook': 'cocinar'}[verb]
    lines = []
    for a in pair:
        for room, sign in [(p, '+'), (n, '-')]:
            fact = _event(verb, a, place=room, polarity=sign)
            lines.append((fact, f"Today {a} will {'not ' if sign == '-' else ''}{verb} in {room}.",
                          f"Hoy {a} {'no ' if sign == '-' else ''}va a {es} en {_ES[room]}."))
        p, n = n, p
    a = r.choice(pair)
    return _row(r, 'combined', lines, _event(verb, a),
                (f'Where will {a} {verb} today?', f'¿Dónde va a {es} {a} hoy?'))


# The other language illustrates the same concept, not necessarily a homonym.
_SENSE = {
    'book': [('will book a table for two', 'va a reservar mesa para dos'),
             ('will borrow a book from the library', 'va a pedir prestado un libro de la biblioteca')],
    'study': [('keeps a desk in the study', 'tiene un escritorio en el despacho'),
              ('reviews a study of bird migration', 'revisa un estudio sobre la migración de las aves')],
    'cocina': [('cooks soup for lunch', 'cocina sopa para el almuerzo'),
               ('installs a sink in the kitchen', 'instala un fregadero en la cocina')],
    'banco': [('sat on a wooden bench', 'se sentó en un banco de madera'),
              ('requested a loan from a cooperative lender', 'pidió un préstamo en un banco cooperativo')],
}
_CONTEXT = {
    'watch': [('decided to watch the birds', 'decidió observar las aves'),
              ('repaired a broken watch', 'reparó un reloj averiado')],
    'bank': [('walked along the bank of the river', 'caminó por la orilla del río'),
             ('cashed a check at the bank', 'cobró un cheque en el banco')],
    'vino': [('came to the concert', 'vino al concierto'), ('tasted red wine', 'probó vino tinto')],
    'vela': [('lit a candle for the birthday cake', 'encendió una vela para la tarta'),
             ('mended a torn sail', 'remendó una vela rota del velero')],
}
# Separate clue task: no held surface, no question about a word or its sense.
_CLUES = {
    'watch': [('look closely at something', 'mirar algo con atención'),
              ('a device that tells the time', 'un aparato que indica la hora')],
    'bank': [('the strip of land bordering a river', 'la franja de tierra que bordea un río'),
             ('an organization that accepts deposits and makes loans', 'una organización que acepta depósitos y concede préstamos')],
    'vino': [('arrived here from elsewhere', 'se presentó aquí desde otro lugar'),
             ('an alcoholic drink made from grapes', 'una bebida alcohólica hecha de uvas')],
    'vela': [('a stick of wax with a wick', 'un cilindro de cera con mecha'),
             ('a sheet of cloth that catches the wind on a boat', 'una tela que recoge el viento en un barco')],
}


def _lexical(r, family, word):
    pair = _pair(r)
    lines = []
    days = r.sample([('Monday', 'lunes'), ('Tuesday', 'martes')], 2)
    templates = {'sense': _SENSE, 'context': _CONTEXT, 'note': _CLUES}[family][word]
    for i, a in enumerate(pair):
        en, es = templates[i]
        day, dia = days[i]
        if family == 'sense':
            words = f'{a} {en}.', f'{a} {es}.'
        elif family == 'context':
            words = f'On {day}, {a} {en}.', f'El {dia}, {a} {es}.'
        else:
            words = f'{a} wrote a clue: {en}.', f'{a} escribió una pista: {es}.'
        fact = _event(family, a, day if family == 'context' else '', polarity='+',
                      value=f.SENSES[word][i][0])
        lines.append((fact, *words))
    a = r.choice(pair)
    query = _event(family, a)
    if family == 'context':
        day, dia = r.choice(days)
        query = _event(family, theme=day)
        question = f'Who is mentioned for {day}?', f'¿A quién se menciona para el {dia}?'
    elif family == 'note':
        question = f'What fits the clue by {a}?', f'¿Qué corresponde a la pista de {a}?'
    else:
        if word in ('book', 'study'):
            en = f'What does “{word}” signify in the example with {a}?'
            contrast = 'una gestión o una obra' if word == 'book' else 'un lugar o un trabajo científico'
            es = f'¿Qué se ilustra en el ejemplo de {a}: {contrast}?'
        else:
            contrast = 'an activity or a room' if word == 'cocina' else 'furniture or an organization'
            en = f'What does the example with {a} illustrate: {contrast}?'
            es = f'¿Qué expresa «{word}» en el ejemplo de {a}?'
        question = en, es
    return _row(r, family, lines, query, question)


def _comparison(r, dimension):
    a, b = _pair(r)
    pred, q = r.choices([dimension, _INVERSE[dimension]], k=2)
    es = {'older': 'es mayor que', 'younger': 'es menor que',
          'heavier': 'pesa más que', 'lighter': 'pesa menos que'}
    fact = _event(pred, a, recipient=b, polarity='+')
    lines = [(fact, f'{a} is {pred} than {b}.', f'{a} {es[pred]} {b}.')]
    x, y = r.sample([a, b], 2)
    return _row(r, 'comparison', lines, _event(q, x, recipient=y),
                (f'Who is {q}, {x} or {y}?', f'¿Quién {es[q][:-4]}, {x} o {y}?'))


def _action(r, q):
    pair = _pair(r)
    lines = []
    for a in pair:
        verb, reason = r.choice(list(_ACTIONS)), r.choice(list(_REASONS))
        fact = _event('do', a, verb, polarity='+', value=reason)
        lines.append((fact, f'{a} will {verb} {reason}.', f'{a} va a {_ES[verb]} {_ES[reason]}.'))
    a = r.choice(pair)
    question = {'action': (f'What will {a} do?', f'¿Qué va a hacer {a}?'),
                'reason': (f'Why will {a} do that?', f'¿Por qué va a hacer eso {a}?'),
                'both': (f'What will {a} do and why?', f'¿Qué va a hacer {a} y por qué?')}[q]
    return _row(r, 'action', lines, _event(q, a), question)


def batch(step: int) -> list[dict]:
    """Replayable by step alone, with bilingual surfaces sharing each graph."""
    r = Random(f'18B:train:{step}')
    rows = [_location(r, broad) for broad in (False, False, True, True)]
    rows += [_transfer(r, double) for double in (False, True)]
    rows += [_activity(r, verb) for verb in ('study', 'cook')]
    rows += [_comparison(r, dim) for dim in ('older', 'heavier')]
    rows += [_lexical(r, 'sense', list(_SENSE)[(2 * step + i) % 4]) for i in range(2)]
    rows += [_lexical(r, task, list(_CONTEXT)[step % 4]) for task in ('context', 'note')]
    rows += [_action(r, q) for q in ('both', ('action', 'reason')[step % 2])]
    r.shuffle(rows)
    return rows
