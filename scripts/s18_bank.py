"""Deterministic MS4 18A contrast bank. No network, model calls or external datasets."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random
import re

if __package__:
    from . import s18_frames as f
    from .s18_synthesis import tokens
else:
    import s18_frames as f
    from s18_synthesis import tokens

LANGS = ('en', 'es')
SPLITS = {'sanity': 2, 'dev': 16, 'confirm': 32}  # worlds per family per changed kind
FAMILIES = ('polarity', 'roles', 'pos', 'sense', 'combined')
CUES = {'pos': (('book', 'watch'), ('cocina', 'vino')),
        'sense': (('bank', 'study'), ('banco', 'vela'))}
SEED = 18042


def deck(values, name):
    values = list(values)
    random.Random(f'{SEED}:{name}').shuffle(values)
    return values


def object_pair(obj, color):
    return (f'the {color[0]} {obj[0]}', f'la {obj[1]} {color[1]}')


def worlds():
    """Allocate once across both languages before rendering. Reserve all permutations."""
    people = iter(deck(combinations(f.NAMES, 2), 'people'))

    # Shuffle role assignments separately inside each word/condition stratum.
    # Never let the order of the name inventory decide who gets the first sense.
    def flips(split, family, kind, count):
        if family not in CUES:
            return deck([0, 1] * (count // 2), (split, family, kind))
        if count == 2:
            return [0, 1]
        by_word = [deck([0, 1] * (count // 4), (split, family, kind, u)) for u in range(2)]
        return [v for row in zip(*by_word, strict=True) for v in row]

    objects = [object_pair(o, c) for o, c in product(f.OBJECTS, f.COLORS)]
    red = objects.pop(0)
    locations = iter([red, *deck(objects, 'location')])
    transfers = iter(deck([red, *objects], 'transfer'))
    rooms = deck(combinations(f.ROOMS, 2), 'rooms')
    for split, count in SPLITS.items():
        for family, kind in product(FAMILIES, ('bag', 'broad')):
            for i, flip in enumerate(flips(split, family, kind, count)):
                if family == 'polarity':
                    x = next(locations)
                    p, n = (f.ROOMS[:2] if x == red else rooms[i % len(rooms)])
                    # Assign the roles of the three shuffled items independently
                    # of their color, the room ordering and their textual position.
                    args = (x, p, n, next(locations), next(locations)) if kind == 'broad' else (x, p, n)
                else:
                    a, b = next(people)
                    if flip:
                        a, b = b, a
                    if family == 'roles':
                        args = (a, b, next(transfers), next(transfers) if kind == 'broad' else None)
                    else:
                        args = (a, b)
                # Identity omits split, kind, frame and row index on purpose.
                identity = args if family == 'polarity' else (sorted(args[:2]), *args[2:])
                key = sha256(json.dumps([family, identity]).encode()).hexdigest()[:16]
                yield split, family, kind, i, key, args


def sentence(pattern, **bindings):
    s = pattern.format(**bindings)
    return s[0].upper() + s[1:]


def join(parts, reverse):
    return ' '.join(parts[::-1] if reverse else parts)


def polarity(language, frame, args, broad, i, order, side):
    x, p, n, *others = args
    yes, no, *questions = f.LOCATION[language][frame]
    column = LANGS.index(language)
    if not broad and side:
        p, n = n, p
    if broad and (i // 2) % 2:
        p, n = n, p
    parts = [(x, (yes, no), (p, n))]
    query, answer = x, p
    if broad:
        # The same passage has all three statuses. Switch only the question.
        missing, conflict = others
        parts.append((missing, (no, no), (p, n)))
        if (i // 4) % 2:
            parts.append((conflict, (yes, no), (n, n)))  # P and not P
        else:
            parts.append((conflict, (yes, yes), (p, n)))  # mutually exclusive rooms
        if side:
            query, answer = ((missing, f.STATUS['missing']) if i % 2 == 0 else
                             (conflict, f.STATUS['conflict']))
        parts = deck(parts, x)
    blocks = []
    for obj, signs, rooms in parts:
        facts = [sentence(t, x=obj[column], p=room[column])
                 for t, room in zip(signs, rooms, strict=True)]
        blocks.append(join(facts, order))
    return join(blocks, order), questions, dict(x=query[column]), answer


def transfer(language, frame, args, broad, i, order, side):
    a, b, x, y = args
    column = LANGS.index(language)
    direct, inverse, *questions = f.TRANSFER[language][frame]
    if not broad and side:
        a, b = b, a
    pattern = (direct, inverse)[order]
    facts = [sentence(pattern, a=a, b=b, x=x[column])]
    if broad:
        facts.append(sentence(pattern, a=b, b=a, x=y[column]))
        if side:
            x, b = y, a
    return join(facts, i % 2), questions, dict(x=x[column]), (b, b)


def lexical(language, frame, args, broad, i, order, side, family):
    column = LANGS.index(language)
    a, b = args
    # Bag changes rebind the same two names; broader changes ask about the
    # other person with both clauses held fixed. Reverse clauses independently.
    if not broad and side:
        a, b = b, a
    target = ((i // 2) % 2) ^ side
    bindings = dict(t=(a, b)[target])
    if family == 'combined':
        first, last, *questions = f.ACTIVITY[language][frame]
        places = (f.ROOMS[(3, 4, 7)[i % 3]], f.ROOMS[0 if language == 'en' else 2])
        pattern = (first, last)[order ^ (i % 2)]
        facts = [sentence(pattern, t=name, p=places[u][column], n=places[1-u][column])
                 for u, name in enumerate((a, b))]
        answer = places[target]
    else:
        word = CUES[family][column][i % 2]
        bindings['word'] = word
        facts = [sentence(p, a=a, b=b) for p in f.LEXICAL[word][frame]]
        questions = f.MEANING[language][frame]
        answer = f.SENSES[word][target]
    return join(facts, order), questions, bindings, answer


def render(lang, split, family, kind, args, i, order, side, control=None):
    params = (lang, list(SPLITS).index(split), args, kind == 'broad', i, order, side)
    if family == 'polarity':
        passage, questions, bindings, answer = polarity(*params)
    elif family == 'roles':
        passage, questions, bindings, answer = transfer(*params)
    else:
        passage, questions, bindings, answer = lexical(*params, family)
    variant = (i // 4 + i // 2) % 2
    if control == 'paraphrase':
        variant = 1 - variant
    elif control == 'irrelevant':
        distractor = ('The window is closed.', 'La ventana está cerrada.')[LANGS.index(lang)]
        passage = join([passage, distractor], order)
    question = questions[variant].format(**bindings)
    return dict(passage=passage, question=question, answer=answer[LANGS.index(lang)]), dict(zip(LANGS, answer))


def build():
    bank = []
    for split, family, kind, i, world, args in worlds():
        for lang, order in product(LANGS, range(2)):
            common = (lang, split, family, kind, args, i, order)
            base = [render(*common, side) for side in range(2)]
            variants = [(kind, base)]
            if split != 'sanity':
                side = (i // 4 + i + order) % 2
                # Use the alternate question on fresh prompts. Never copy a
                # changed item directly into a stable pair.
                alternate = render(*common, side, control='paraphrase')
                if (i + i // 2) % 2:
                    other = render(*common, side, control='irrelevant')
                else:
                    other = render(*common[:-1], 1-order, side, control='paraphrase')
                variants.append(('stable', [alternate, other]))
            for label, pair in variants:
                key = f'{lang}-{world}-{order}-{label}'
                if sha256(key.encode()).digest()[0] % 2:
                    pair.reverse()
                items, targets = zip(*pair, strict=True)
                bank.append(dict(id=key, world=world, lang=lang, split=split, family=family,
                                 kind=label, source_kind=kind, order=order,
                                 items=list(items), targets=list(targets)))
    return deck(bank, 'rows')


def audit(bank):
    counts, splits, prompts, first = Counter(), {}, set(), Counter()
    ids, broad_ranks = set(), Counter()
    for pair in bank:
        lang, split, family, kind = (pair[k] for k in ('lang', 'split', 'family', 'kind'))
        if pair['id'] in ids or splits.setdefault(pair['world'], split) != split:
            raise ValueError('reused ID or split leakage')
        ids.add(pair['id'])
        counts[lang, split, family, kind] += 1
        a, b = pair['items']
        if (a['answer'] == b['answer']) != (kind == 'stable') or a == b:
            raise ValueError('wrong answer relation')
        for item, targets in zip(pair['items'], pair['targets'], strict=True):
            text = (item['passage'], item['question'])
            if re.search(r'[\[\]{}]', ' '.join(text)) or not text[1].endswith('?'):
                raise ValueError('malformed text')
            if set(targets) != set(LANGS) or item['answer'] != targets[lang]:
                raise ValueError('wrong bilingual key')
            if text in prompts:
                raise ValueError('reused passage and question')
            prompts.add(text)
        if kind == 'broad':
            if a['passage'] != b['passage'] or a['question'] == b['question']:
                raise ValueError('broad contrast must change only the question')
            if family in ('pos', 'sense', 'combined'):
                col = LANGS.index(lang)
                words = set(tokens(a['passage']))
                names = [n for n in f.NAMES if n.casefold() in words]
                if family == 'combined':
                    word = ('study', 'cocina')[col]
                    second = f.ROOMS[(0, 2)[col]][col]
                else:
                    word, = [w for w in CUES[family][col] if w in tokens(a['question'])]
                    second = f.SENSES[word][1][col]
                for item in (a, b):
                    who, = [n for n in names if n.casefold() in tokens(item['question'])]
                    rank_hit = (names.index(who) == 1) == (item['answer'] == second)
                    broad_ranks[lang, split, family, word, rank_hit] += 1
        if kind == 'bag':
            if a['question'] != b['question'] or Counter(tokens(a['passage'])) != Counter(tokens(b['passage'])):
                raise ValueError('bag mismatch')
            if family in ('polarity', 'roles', 'combined'):
                for item in (a, b):
                    text = item['passage'].casefold()
                    if family == 'combined':
                        # Only consider locations in the target person's sentence.
                        who, = [n for n in f.NAMES if n.casefold() in tokens(item['question'])]
                        text, = [s for s in text.split('.') if who.casefold() in tokens(s)]
                    answers = [a['answer'], b['answer']]
                    positions = [re.search(r'\b' + re.escape(x.casefold()) + r'\b', text).start()
                                 for x in answers]
                    hit = answers[positions.index(min(positions))] == item['answer']
                    first[lang, split, family, hit] += 1
    for lang, split, family in product(LANGS, SPLITS, FAMILIES):
        total = SPLITS[split] * 2
        for label, n in [('bag', total), ('broad', total), ('stable', 0 if split == 'sanity' else total * 2)]:
            if counts[lang, split, family, label] != n:
                raise ValueError('wrong quota')
        if family in ('polarity', 'roles', 'combined'):
            if first[lang, split, family, True] != total or first[lang, split, family, False] != total:
                raise ValueError(f'first-mention skew: {lang}/{split}/{family}')
    for (*key, hit), count in broad_ranks.items():
        if key[1] != 'sanity' and count != broad_ranks[(*key, not hit)]:
            raise ValueError('participant rank leaks meaning')
    if len(splits) != 500 or len(bank) != 3920:
        raise ValueError('wrong world or pair count')
    return dict(pairs=len(bank), unique_prompts=len(prompts), world_groups=len(splits),
                first_correct={'/'.join(key[:3]): n for key, n in first.items() if key[3]})


def export(folder):
    bank = build()
    manifest = dict(seed=SEED, audit=audit(bank), files={}, purpose='18A synthetic evaluation only')
    folder.mkdir(parents=True, exist_ok=False)
    for lang, split in product(LANGS, SPLITS):
        filename = f'{lang}-{split}.jsonl'
        rows = [x for x in bank if x['lang'] == lang and x['split'] == split]
        raw = ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in rows).encode()
        (folder / filename).write_bytes(raw)
        manifest['files'][filename] = dict(pairs=len(rows), sha256=sha256(raw).hexdigest())
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    print(export(parser.parse_args().destination)['audit'])
