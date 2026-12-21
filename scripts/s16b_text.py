"""16B normalized bilingual grammar for scripts.s16_data.draw worlds."""
import re
from functools import lru_cache

from trashpanda.cognition import tasks


# One sentence per fact. Repeating both endpoints also spells out self-loops.
_GRAPH = {
    'en': {
        'N0': 'route {label} goes from {src} to {dst} .',
        'N1': 'from {src} , route {label} leads to {dst} .',
        'N2': 'at {src} , take {label} to {dst} .',
        'VF': 'from {src} to {dst} , take {label} .',
        'PF': 'take {label} from {src} to {dst} .',
    },
    'es': {
        'N0': 'la ruta {label} va desde {src} hasta {dst} .',
        'N1': 'desde {src} , la ruta {label} lleva a {dst} .',
        'N2': 'en {src} , toma {label} hasta {dst} .',
        'VF': 'desde {src} hasta {dst} , toma {label} .',
        'PF': 'toma {label} desde {src} hasta {dst} .',
    },
}
_ROUTE = {
    'en': {
        'N0': 'start at {start} and take {path} . where do you arrive ?',
        'N1': 'where do you arrive if you take {path} from {start} ?',
        'N2': 'you start at {start} . if you follow {path} , where do you arrive ?',
        'VQ': 'if you start at {start} and take {path} , where do you arrive ?',
        'VF': 'from {start} , follow {path} . where do you arrive ?',
        'PQ': 'where do you arrive if you start at {start} and follow {path} ?',
        'PF': 'you take {path} from {start} . where do you arrive ?',
    },
    'es': {
        'N0': 'empieza en {start} y toma {path} . ¿ adónde llegas ?',
        'N1': '¿ adónde llegas si tomas {path} desde {start} ?',
        'N2': 'empiezas en {start} . si sigues {path} , ¿ adónde llegas ?',
        'VQ': 'si empiezas en {start} y tomas {path} , ¿ adónde llegas ?',
        'VF': 'desde {start} , toma {path} . ¿ adónde llegas ?',
        'PQ': '¿ adónde llegas si empiezas en {start} y sigues {path} ?',
        'PF': 'tomas {path} desde {start} . ¿ adónde llegas ?',
    },
}
_BOX = {
    'en': {
        'N0': 'box {key} contains {value} .',
        'N1': '{value} is in box {key} .',
        'N2': 'in box {key} , there is {value} .',
        'VF': 'you find {value} in box {key} .',
        'PF': 'there is {value} in box {key} .',
    },
    'es': {
        'N0': 'la caja {key} contiene {value} .',
        'N1': '{value} está dentro de la caja {key} .',
        'N2': 'en la caja {key} hay {value} .',
        'VF': 'encuentras {value} en la caja {key} .',
        'PF': 'hay {value} en la caja {key} .',
    },
}
_LOOKUP = {
    'en': {
        'N0': 'what is in box {target} ?',
        'N1': 'which value is in box {target} ?',
        'N2': 'what do you find in box {target} ?',
        'VQ': 'which value do you find in box {target} ?',
        'VF': 'in box {target} , what do you find ?',
        'PQ': 'what is there in box {target} ?',
        'PF': 'in box {target} , which value is there ?',
    },
    'es': {
        'N0': '¿ qué hay en la caja {target} ?',
        'N1': '¿ qué valor está en la caja {target} ?',
        'N2': '¿ qué encuentras en la caja {target} ?',
        'VQ': '¿ qué valor encuentras en la caja {target} ?',
        'VF': 'en la caja {target} , ¿ qué encuentras ?',
        'PQ': '¿ qué valor hay dentro de la caja {target} ?',
        'PF': 'en la caja {target} , ¿ qué valor hay ?',
    },
}
_THEN = {'en': ' then ', 'es': ' y luego '}


def _forms(kind, lang, family):
    facts, questions = {'graph': (_GRAPH, _ROUTE), 'variables': (_BOX, _LOOKUP)}[kind]
    base = 'N0' if family in ('VQ', 'PQ') else family
    return facts[lang][base], questions[lang][family]


def render(task, lang, family) -> str:
    if family == 'C':
        return tasks.render(task, lang, 0)
    fact, question = _forms(task['family'], lang, family)
    if task['family'] == 'graph':
        rows = [fact.format(src=s, label=label, dst=d) for s, label, d in task['edges']]
        query = question.format(start=task['start'], path=_THEN[lang].join(task['labels']))
    else:
        rows = [fact.format(key=k, value=v) for _, k, v in task['instructions']]
        query = question.format(target=task['target'])
    return ' '.join([*rows, query])


def vocab(lang) -> list[str]:
    words = set(tasks.ENTITIES + tasks.LABELS + tasks.VALUES)
    words.update(_THEN[lang].split())
    words.update([';', {'en': 'set', 'es': 'pon'}[lang]])
    forms = list(tasks.TEMPLATES[lang][0][:2])
    for kind in ('graph', 'variables'):
        for family in ('N0', 'N1', 'N2'):
            forms.extend(_forms(kind, lang, family))
    for form in forms:
        words.update(w for w in form.split() if not w.startswith('{'))
    return ['<pad>', '<bos>', '<eos>', '<unk>', *sorted(words)]


@lru_cache(maxsize=2)
def _grammar(lang):
    # Compile literal words and typed slots, not a cache of rendered examples.
    slots = dict.fromkeys(('src', 'dst', 'start', 'key', 'target'), 'e[0-7]')
    slots.update(label='l[0-7]', value='v[0-7]', path=f'l[0-7](?:{_THEN[lang]}l[0-7])?')

    def compile_form(form):
        def pattern(word):
            if not word.startswith('{'):
                return re.escape(word)
            name = word[1:-1]
            return f'(?P<{name}>{slots[name]})'
        return re.compile(' '.join(map(pattern, form.split())))

    return [(kind, *map(compile_form, _forms(kind, lang, family)))
            for kind in ('graph', 'variables') for family in _ROUTE[lang]]


def parse(text, lang) -> dict:
    """Recover ordered rows and query from text alone, without a family hint."""
    if text.startswith(('graph ', 'grafo ', 'variables ')):
        return tasks.parse(text, lang)
    for kind, fact, question in _grammar(lang):
        pos = 0
        rows = []
        while match := fact.match(text, pos):
            if text[match.end():match.end() + 1] != ' ':
                break
            if kind == 'graph':
                rows.append([match['src'], match['label'], match['dst']])
            else:
                rows.append(['set', match['key'], match['value']])
            pos = match.end() + 1
        query = question.fullmatch(text, pos)
        if not query:
            continue
        if kind == 'variables' and len(rows) == 3:
            return dict(family=kind, instructions=rows, target=query['target'])
        if kind == 'graph':
            labels = query['path'].split(_THEN[lang])
            if len(rows) == (2 if len(labels) == 1 else 6):
                return dict(family=kind, edges=rows, start=query['start'], labels=labels)
    raise ValueError('Text is outside the 16B grammar')
