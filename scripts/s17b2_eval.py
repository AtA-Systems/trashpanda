"""17B2: compare training exposures on the same typed wire, without saving outputs."""
from os.path import commonprefix

import torch

from s17b_eval import _decode, _distance, _known, _names
from s17b_train import make_decoder
from s17b2_data import ARMS, LANGS, splits


@torch.no_grad()
def validate(fit):
    data = splits()
    short, long = data['val'], data['val_long']
    training = fit.model.training
    try:
        fit.model.eval()
        _, hits = _decode(fit.model, short + long, fit.lang, 'typed')
    finally:
        fit.model.train(training)
    return dict(short=sum(hits[n] for n in short), long=sum(hits[n] for n in long),
                n=len(short), **{k: v['correct'] for k, v in _known(hits).items()})


def _characters(name, row):
    text = row.text
    return (not row.exhausted, not row.exhausted and len(text) < len(name),
            1 - _distance(name, text) / max(len(name), len(text)),
            len(commonprefix((name, text))) / len(name))


def _diagnostics(names, metrics):
    """Macro means. Joint requires both terminations, flags either early EOS,
    and takes the worse character score per name for each metric.
    """
    terminated = premature = 0
    normalized = prefix = 0.
    for name in names:
        ends, early, edits, prefixes = zip(*(m[name] for m in metrics))
        terminated += all(ends)
        premature += any(early)
        normalized += min(edits)
        prefix += min(prefixes)
    return dict(terminated=terminated, premature_eos=premature,
                normalized_char_accuracy=normalized / len(names),
                prefix_char_accuracy=prefix / len(names))


def _paired(names, short, wide):
    return dict(n=len(names), gains=sum(wide[n] and not short[n] for n in names),
                losses=sum(short[n] and not wide[n] for n in names))


def _group(data, languages):
    scores, hits = {}, {}
    for condition in languages[0]:
        flags, metrics = zip(*(lang[condition] for lang in languages))
        joint = {k: all(f[k] for f in flags) for k in flags[0]}
        hits[condition] = joint
        scores[condition] = _known(joint)
        for split in ('test', 'long'):
            names = data[split]
            summary = _names(names, joint, None)
            summary.update(_diagnostics(names, metrics))
            for length, bucket in summary['by_length'].items():
                bucket.update(_diagnostics([n for n in names if len(n) == int(length)], metrics))
            scores[condition][split] = summary
    scores['paired'] = {}
    for split in ('test', 'long'):
        names = data[split]
        paired = _paired(names, hits['short'], hits['wide'])
        paired['by_length'] = {
            str(k): _paired([n for n in names if len(n) == k], hits['short'], hits['wide'])
            for k in sorted(set(map(len, names)))
        }
        scores['paired'][split] = paired
    return scores


@torch.no_grad()
def final(load):
    """Load each CPU state once. Ablation removes spelling slots, not weights."""
    data = splits()
    names = data['test'] + data['long']
    model = make_decoder(1702000, 'cpu').eval()
    starts = {}
    for start in range(3):
        results = {lang: {} for lang in LANGS}
        for lang in LANGS:
            for arm in ARMS:
                model.load_state_dict(load(f'{start}-{lang}-{arm}'))
                flags = None
                for condition, wire in ((arm, 'typed'), (arm + '_ablated', 'class')):
                    rows, flags = _decode(model, names, lang, wire, reuse=flags)
                    results[lang][condition] = flags, {n: _characters(n, rows[n]) for n in names}
        scores = {lang: _group(data, [results[lang]]) for lang in LANGS}
        scores['both'] = _group(data, list(results.values()))
        starts[str(start)] = scores
    return {'starts': starts}
