"""18A generator pilot: model-authored wording, programmatic counterfactuals.

This builds disposable development examples, not training or confirmation data.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class Spec:
    family: str
    entities: tuple[str, str]
    scene: str
    ask: str
    answers: tuple[str, str]
    cue: str = ''


def specs(lang):
    if lang not in ('en', 'es'):
        raise ValueError(lang)
    en = lang == 'en'
    names = ('Ana', 'Eva')
    rooms = ('the study', 'the garage') if en else ('el despacho', 'el garaje')
    rows = [
        Spec('polarity', rooms, 'Red cup currently in [A], explicitly not in [B].',
             'Current location of the red cup?', rooms),
        Spec('polarity', names, '[B] did not sign the letter. [A] did sign it.',
             'Who signed the letter?', names),
        Spec('roles', names, '[A] handed a key to [B].', 'Who received the key?', names[::-1]),
        Spec('roles', names, '[B] lent a bicycle to [A].', 'Who lent the bicycle?', names[::-1]),
    ]
    if en:
        rows += [
            Spec('pos', names, '[A] will book a ticket. [B] will read a book.',
                 'What does book mean in the clause about Ana?', ('reserve', 'publication'), 'book'),
            Spec('pos', names, '[B] will watch a race. [A] wears a watch.',
                 'What does watch mean in the clause about Ana?', ('timepiece', 'observe'), 'watch'),
            Spec('sense', names, '[A] sat on a river bank. [B] visited a bank for a loan.',
                 'Which sense of bank applies to Ana?', ('riverside', 'financial institution'), 'bank'),
            Spec('sense', names, '[B] read a scientific study. [A] entered a study in a house.',
                 'Which sense of study applies to Ana?', ('room', 'research'), 'study'),
            Spec('combined', names, '[A] will study in the kitchen, NOT in the study. [B] will study in the study, NOT in the kitchen.',
                 'Where will Ana study?', ('the kitchen', 'the study'), 'study'),
            Spec('combined', names, '[B] will NOT book the trip but will read a book. [A] will book the trip but NOT read a book.',
                 'Who will reserve the trip?', names, 'book'),
        ]
    else:
        rows += [
            Spec('pos', names, '[A] cooks rice. [B] cleans the kitchen.',
                 'What does cocina mean in the clause about Ana?', ('prepara comida', 'habitación'), 'cocina'),
            Spec('pos', names, '[B] came home. [A] served wine.',
                 'What does vino mean in the clause about Ana?', ('bebida', 'llegó'), 'vino'),
            Spec('sense', names, '[A] sat on a park bench. [B] visited a bank for a loan.',
                 'Which sense of banco applies to Ana?', ('asiento', 'entidad financiera'), 'banco'),
            Spec('sense', names, '[B] lit a candle. [A] raised a sail on a boat.',
                 'Which sense of vela applies to Ana?', ('parte de un barco', 'objeto de cera'), 'vela'),
            Spec('combined', names, '[A] cooks in the garden, NOT in the kitchen. [B] cooks in the kitchen, NOT in the garden.',
                 'Where does Ana cook?', ('el jardín', 'la cocina'), 'cocina'),
            Spec('combined', names, '[B] did NOT come to dinner but sent wine. [A] came to dinner but did NOT send wine.',
                 'Who came to dinner?', names, 'vino'),
        ]
    return rows


def prompt(lang):
    language = {'en': 'English', 'es': 'Spanish'}[lang]
    tasks = []
    for i, s in enumerate(specs(lang)):
        tasks.append(dict(id=i, scene=s.scene, question_intent=s.ask, required_word=s.cue,
                          substitutions=dict(zip(('[A]', '[B]'), s.entities, strict=True))))
    return f'''Write natural {language} reading passages and questions. No tools or files.
Return only the requested JSON, one row per id. Do not answer the questions.
Each passage is a fluent paraphrase of its scene, one or two sentences. Use [A]
and [B] exactly once EACH in the passage, literally with brackets, never their
substitutions. Both orders of substituting the given names or rooms must work;
rooms include their articles. No extra facts. Vary voice and word order.
If required_word is nonempty, use that exact surface word in BOTH senses in the
passage (at least twice). Keep all positive and negative facts explicit.
Write one natural {language} question per intent. Questions never contain markers;
if intent mentions Ana use the literal name Ana. Do not give answer choices.
Use correct punctuation and accents. Tasks:\n''' + json.dumps(tasks, ensure_ascii=False)


def schema():
    row = dict(type='object', additionalProperties=False, required=['id', 'passage', 'question'],
               properties={'id': {'type': 'integer'}, 'passage': {'type': 'string'},
                           'question': {'type': 'string'}})
    return dict(type='object', additionalProperties=False, required=['rows'],
                properties={'rows': {'type': 'array', 'items': row}})


def tokens(s):
    return re.findall(r'\w+|[^\w\s]', unicodedata.normalize('NFC', s).casefold())


def pair(lang, spec, row):
    if set(row) != {'id', 'passage', 'question'}:
        raise ValueError('fields')
    p, q = row['passage'], row['question']
    if any(not isinstance(x, str) or not 1 <= len(x) <= 500 or not x.isprintable() for x in (p,q)):
        raise ValueError('text')
    if not q.endswith('?') or q.count('?') != 1 or (lang == 'es' and q.count('¿') != 1):
        raise ValueError('question punctuation')
    if 'Ana' in spec.ask and 'ana' not in tokens(q):
        raise ValueError('query entity')
    if p.count('[A]') != 1 or p.count('[B]') != 1:
        raise ValueError('marker count')
    if any(re.search(r'\b' + re.escape(x) + r'\b', p, re.IGNORECASE) for x in spec.entities):
        raise ValueError('literal substitution')
    if spec.cue and tokens(p).count(spec.cue) < 2:
        raise ValueError('missing ambiguous form')
    variants = [p.replace('[A]', a).replace('[B]', b) for a,b in (spec.entities, spec.entities[::-1])]
    if any(re.search(r'[\[\]]', v) for v in [*variants, q]):
        raise ValueError('unexpected marker')
    a, b = map(tokens, variants)
    if a == b or Counter(a) != Counter(b):
        raise ValueError('token mismatch')
    return dict(id=row['id'], family=spec.family, lang=lang, question=q,
                passages=variants, answers=list(spec.answers))


def validate(lang, payload):
    bank = specs(lang)
    if not isinstance(payload, dict) or set(payload) != {'rows'}:
        raise ValueError('invalid response')
    rows = payload['rows']
    if not isinstance(rows, list) or any(not isinstance(r, dict) or type(r.get('id')) is not int
                                         or not 0 <= r['id'] < len(bank) for r in rows):
        raise ValueError('invalid ids')
    accepted, rejected, seen = [], {}, set()
    for i, spec in enumerate(bank):
        found = [r for r in rows if r['id'] == i]
        if len(found) != 1:
            rejected[i] = 'missing or repeated id'
            continue
        try:
            out = pair(lang, spec, found[0])
            key = tuple(sorted(tuple(tokens(p)) for p in out['passages']))
            if key in seen:
                raise ValueError('duplicate pair')
            seen.add(key)
            accepted.append(out)
        except ValueError as e:
            rejected[i] = str(e)
    return dict(candidates=accepted, rejected=rejected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lang', choices=('en', 'es'))
    parser.add_argument('--response', type=Path)
    args = parser.parse_args()
    if args.response:
        print(json.dumps(validate(args.lang, json.loads(args.response.read_bytes())), ensure_ascii=False))
    else:
        print(prompt(args.lang))
