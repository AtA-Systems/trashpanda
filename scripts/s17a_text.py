"""Exploratory 17A synthetic wording, NOT independent writer panels.

Pairs in each row are EN then ES; keep translations in the same split.
The tiny per-domain inventory forces reuse of clauses, especially for boxes.
Some rows use dialogue, echo questions or inventory-style fragments. Review
naturalness, sibling similarity and register/length balance before any freeze.
"""
from scripts import s16b_text as base


# N0–N2 are inherited. Each subsequent row: EN fact, EN query, ES fact, ES query.
_GRAPH = {
    'train': (
        ('follow route {label} at {src} to arrive at {dst} .',
         'you start at {start} and follow {path} . where do you arrive ?',
         'en {src} tomas la ruta {label} y llegas a {dst} .',
         'empiezas en {start} y sigues {path} . ¿ adónde llegas ?'),
        ('if you take {label} from {src} , you arrive at {dst} .',
         'start at {start} . where do you arrive if you take {path} ?',
         'si tomas {label} desde {src} , llegas a {dst} .',
         'empieza en {start} . ¿ adónde llegas si tomas {path} ?'),
        ('{label} leads from {src} to {dst} .',
         'from {start} , where do you arrive if you follow {path} ?',
         '{label} lleva desde {src} hasta {dst} .',
         'desde {start} , ¿ adónde llegas si sigues {path} ?'),
        ('to arrive at {dst} from {src} , take route {label} .',
         'you take {path} . if you start at {start} , where do you arrive ?',
         'desde {src} llegas a {dst} si tomas la ruta {label} .',
         'tomas {path} . si empiezas en {start} , ¿ adónde llegas ?'),
        ('from {src} , {label} leads you to {dst} .',
         'if you follow {path} from {start} , where do you arrive ?',
         'si tomas {label} en {src} , la ruta lleva a {dst} .',
         'si sigues {path} desde {start} , ¿ adónde llegas ?'),
        ('from {src} you arrive at {dst} if you take {label} .',
         'take {path} . where do you arrive if you start at {start} ?',
         'llegas desde {src} hasta {dst} si sigues {label} .',
         'toma {path} . ¿ adónde llegas si empiezas en {start} ?'),
        ('start at {src} and follow {label} to {dst} .',
         'you start at {start} . where do you arrive if you follow {path} ?',
         'empieza en {src} y toma la ruta {label} hasta {dst} .',
         'empiezas en {start} . ¿ adónde llegas si sigues {path} ?'),
        ('from {src} , you take {label} and arrive at {dst} .',
         'if you start at {start} , where do you arrive if you take {path} ?',
         'desde {src} , tomas {label} y llegas a {dst} .',
         'si empiezas en {start} , ¿ adónde llegas si tomas {path} ?'),
        ('route {label} goes to {dst} from {src} .',
         'where do you arrive from {start} if you follow {path} ?',
         'la ruta {label} va a {dst} desde {src} .',
         '¿ adónde llegas desde {start} si sigues {path} ?'),
    ),
    'val': (
        ('take route {label} at {src} and arrive at {dst} .',
         'if you take {path} , where do you arrive from {start} ?',
         'toma la ruta {label} en {src} y llegas a {dst} .',
         'si tomas {path} , ¿ adónde llegas desde {start} ?'),
        ('take {label} from {src} . where do you arrive ? {dst} .',
         'start at {start} . take {path} . where do you arrive ?',
         'desde {src} , ¿ adónde llegas si tomas {label} ? a {dst} .',
         'empieza en {start} . toma {path} . ¿ adónde llegas ?'),
    ),
    'test': (
        ('you arrive at {dst} if you follow {label} from {src} .',
         'you start at {start} , take {path} and arrive where ?',
         'llegas a {dst} si sigues {label} desde {src} .',
         'empiezas en {start} , tomas {path} y ¿ adónde llegas ?'),
        ('route {label} from {src} leads to {dst} .',
         'where do you arrive if , from {start} , you take {path} ?',
         'la ruta {label} desde {src} lleva a {dst} .',
         '¿ adónde llegas si , desde {start} , tomas {path} ?'),
        ('if you start at {src} , {label} goes to {dst} .',
         'you start from {start} . you follow {path} . where do you arrive ?',
         'si empiezas en {src} , {label} va hasta {dst} .',
         'empiezas desde {start} . sigues {path} . ¿ adónde llegas ?'),
        ('you follow route {label} to {dst} from {src} .',
         'start from {start} and follow {path} . you arrive where ?',
         'sigues la ruta {label} hasta {dst} desde {src} .',
         'empieza desde {start} y toma {path} . ¿ llegas adónde ?'),
    ),
}

_BOX = {
    'train': (
        ('box {key} contains value {value} .',
         'in box {target} , what is there ?',
         '¿ qué contiene la caja {key} ? {value} .',
         '¿ qué hay dentro de la caja {target} ?'),
        ('in box {key} you find {value} .',
         'what value is in box {target} ?',
         'en la caja {key} encuentras {value} .',
         '¿ qué valor hay en la caja {target} ?'),
        ('you find box {key} contains {value} .',
         'find what is in box {target} .',
         'dentro de la caja {key} está {value} .',
         '¿ qué está dentro de la caja {target} ?'),
        ('box {key} . in there is {value} .',
         'what do you find there in box {target} ?',
         'la caja {key} . dentro hay {value} .',
         '¿ qué encuentras dentro de la caja {target} ?'),
        ('what is in box {key} ? {value} .',
         'in box {target} , which value do you find ?',
         '¿ qué hay en la caja {key} ? {value} .',
         '¿ qué valor encuentras dentro de la caja {target} ?'),
        ('in box {key} is {value} .',
         'which value do you find is in box {target} ?',
         'en la caja {key} está {value} .',
         '¿ qué valor está dentro de la caja {target} ?'),
        ('{value} is what you find in box {key} .',
         'find what value box {target} contains .',
         '{value} está en la caja {key} .',
         '¿ qué valor contiene la caja {target} ?'),
        ('you find {value} is in box {key} .',
         'find which value is in box {target} .',
         'dentro de la caja {key} encuentras {value} .',
         '¿ qué contiene la caja {target} ?'),
        ('box {key} . you find {value} in there .',
         'which value is there in box {target} ?',
         'la caja {key} . dentro encuentras {value} .',
         '¿ en la caja {target} qué hay ?'),
    ),
    'val': (
        ('what you find in box {key} is {value} .',
         'box {target} . what do you find in there ?',
         'hay {value} dentro de la caja {key} .',
         'la caja {target} . ¿ qué encuentras dentro ?'),
        ('value {value} is in box {key} .',
         'in box {target} , what value is there ?',
         'encuentras {value} dentro de la caja {key} .',
         'dentro de la caja {target} ¿ qué valor hay ?'),
    ),
    'test': (
        ('box {key} . value {value} .',
         'box {target} contains what ?',
         'la caja {key} . valor {value} .',
         '¿ la caja {target} contiene qué ?'),
        ('which value is in box {key} ? you find {value} .',
         'you find which value in box {target} ?',
         '¿ qué valor contiene la caja {key} ? contiene {value} .',
         '¿ encuentras qué valor en la caja {target} ?'),
        ('what is in box {key} is {value} .',
         'box {target} . what is in there ?',
         '¿ qué está dentro de la caja {key} ? está {value} .',
         'la caja {target} . ¿ qué hay dentro ?'),
        ('box {key} contains what value ? {value} .',
         'in box {target} you find what value ?',
         'dentro de la caja {key} hay {value} .',
         '¿ dentro de la caja {target} hay qué valor ?'),
    ),
}


def render(task, lang, bank, index, question_only=False):
    """Render ordered 16B facts and query; question_only substitutes N0 facts."""
    frames = {'graph': _GRAPH, 'variables': _BOX}[task['family']][bank]
    offset = {'en': 0, 'es': 2}[lang]
    if index < 0:
        raise IndexError(index)
    if bank == 'train' and index < 3:
        if not question_only:
            return base.render(task, lang, f'N{index}')
        _, query = base._forms(task['family'], lang, f'N{index}')
    else:
        row = frames[index - 3 if bank == 'train' else index]
        fact, query = row[offset:offset + 2]
    if question_only:
        fact, _ = base._forms(task['family'], lang, 'N0')
    if task['family'] == 'graph':
        rows = [fact.format(src=s, label=l, dst=d) for s, l, d in task['edges']]
        question = query.format(start=task['start'], path=base._THEN[lang].join(task['labels']))
    else:
        rows = [fact.format(key=k, value=v) for _, k, v in task['instructions']]
        question = query.format(target=task['target'])
    return ' '.join([*rows, question])
