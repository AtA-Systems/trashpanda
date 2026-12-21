"""17B greedy scoring. Only the caller authorizes final checkpoint access."""
from unicodedata import combining, normalize

import torch

from s17b_data import ARMS, KNOWN, LANGS, pairs, render, slots, splits
from s17b_train import make_decoder


def _decode(model, names, lang, arm, reuse=None):
    # All class literals (also typed with spelling removed) have identical wires.
    literals = names if arm == 'typed' else names[:1]
    examples = [('literal', name) for name in literals]
    if reuse is None:
        examples.extend(KNOWN)
    device = next(model.parameters()).device
    rows = model.decode(slots(examples, arm).to(device))
    predictions = dict(zip(literals, rows[:len(literals)], strict=True))
    if arm == 'class':
        predictions = dict.fromkeys(names, rows[0])
    hits = {name: not row.exhausted and row.text == name for name, row in predictions.items()}
    if reuse is not None:
        hits.update({x: reuse[x] for x in KNOWN})
        return predictions, hits
    for example, row in zip(KNOWN, rows[len(literals):], strict=True):
        hits[example] = not row.exhausted and row.text == render(example, lang)
    return predictions, hits


def _known(hits):
    return {kind: _score(hits[x] for x in KNOWN if x[0] == kind) for kind in ('concept', 'status')}


@torch.no_grad()
def validate(fit):
    names = splits()['val']
    training = fit.model.training
    try:
        fit.model.eval()
        rows, hits = _decode(fit.model, names, fit.lang, fit.arm)
    finally:
        fit.model.train(training)
    return dict(names=len(names), correct=sum(hits[n] for n in names),
                terminated=sum(not r.exhausted for r in rows.values()),
                **{k: v['correct'] for k, v in _known(hits).items()})


def _distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (x != y)))
        prev = row
    return prev[-1]


def _plain(text):
    return ''.join(c for c in normalize('NFD', text) if not combining(c))


def _score(flags):
    flags = list(flags)
    correct = sum(flags)
    return dict(n=len(flags), correct=correct, exact=correct / len(flags) if flags else None)


def _names(names, hits, rows):
    result = _score(hits[n] for n in names)
    result['by_length'] = {str(k): _score(hits[n] for n in names if len(n) == k)
                           for k in sorted(set(map(len, names)))}
    result['accented'] = _score(hits[n] for n in names if _plain(n) != n)
    if rows is not None:
        outputs = [(n, rows[n].text) for n in names]
        result.update(
            terminated=sum(not rows[n].exhausted for n in names),
            length_correct=sum(len(n) == len(t) for n, t in outputs),
            mean_edit_distance=sum(_distance(n, t) for n, t in outputs) / len(names),
            case_only=sum(n != t and n.casefold() == t.casefold() for n, t in outputs),
            diacritic_only=sum(n != t and _plain(n) == _plain(t) for n, t in outputs),
        )
    return result


def _summary(data, hits, rows=None):
    result = {key: _names(data[key], hits, rows) for key in ('test', 'long')}
    result['pairs'] = {kind: _score(hits[a] and hits[b] for a, b in pairs()
                                    if (sorted(a) == sorted(b)) == permutation)
                       for kind, permutation in [('minimal', False), ('permute', True)]}
    result.update(_known(hits))
    return result


def _deltas(scores):
    def rates(s):
        return {k: s[k]['exact'] for k in ('test', 'long', 'concept', 'status')} | {
            k: v['exact'] for k, v in s['pairs'].items() if v['n']
        }

    result = {}
    for a, b in [('typed', 'class'), ('typed', 'ablated'), ('ablated', 'class')]:
        left, right = rates(scores[a]), rates(scores[b])
        result[f'{a}_minus_{b}'] = {k: v - right[k] for k, v in left.items()}
    return result


@torch.no_grad()
def final(load):
    """Load each fit once. 'ablated' uses typed weights on the class wire."""
    data = splits()
    names = data['test'] + data['long']
    report = {'class_ceiling': {k: 1 / len(data[k]) for k in ('test', 'long')}, 'starts': {}}
    model = make_decoder(1702000, 'cpu').eval()
    for start in range(3):
        scores, hits = {}, {}
        for lang in LANGS:
            scores[lang], hits[lang] = {}, {}
            for arm in ARMS:
                model.load_state_dict(load(f'{start}-{lang}-{arm}'))
                rows, flags = _decode(model, names, lang, arm)
                scores[lang][arm] = _summary(data, flags, rows)
                hits[lang][arm] = flags
                if arm == 'typed':
                    rows, ablated = _decode(model, names, lang, 'class', reuse=flags)
                    scores[lang]['ablated'] = _summary(data, ablated, rows)
                    hits[lang]['ablated'] = ablated
        scores['both'] = {}
        for condition in hits['en']:
            en, es = (hits[lang][condition] for lang in LANGS)
            scores['both'][condition] = _summary(data, {k: en[k] and es[k] for k in en})
        for group in scores.values():
            group['deltas'] = _deltas(group)
        report['starts'][str(start)] = scores
    return report
