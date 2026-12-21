"""Compare terminal 16B validation readouts offline, without model dependencies."""
import argparse
import json
from itertools import product
from pathlib import Path

# Pin the validation protocol here so reading reports needs only the standard library.
PARENTS = ('13100', '13101', '13102')
LANGS = ('en', 'es')
WIDTHS = (64, 128, 256, 512)
GROUPS = ('one', 'early', 'late', 'variables')
CONDITIONS = ('C', 'N', 'P')
FITS = {f'{p}-{lang}-{w}': (p, lang, w) for p, lang, w in product(PARENTS, LANGS, WIDTHS)}


def _keys(obj, expected, where):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f'Unexpected coverage at {where}: expected {sorted(expected)}')


def _routes(routes, source, where, structured=None):
    _keys(routes, [f'{source}->{dst}' for dst in LANGS], where)
    result = []
    for dst in LANGS:
        route = f'{source}->{dst}'
        counts = routes[route]
        flags = counts['flags']
        if (not isinstance(flags, list) or len(flags) != 32 or not all(type(f) is bool for f in flags)
                or counts['pairs'] != 32 or counts['both_correct'] != sum(flags)):
            raise ValueError(f'Invalid flags or pair counts at {where}/{route}')
        if structured is not None:
            ref = structured[f'structured->{dst}']['flags']
            if (counts['structured_pairs'] != sum(ref) or counts['structured_both_correct'] !=
                    sum(a and b for a, b in zip(flags, ref, strict=True))):
                raise ValueError(f'Inconsistent structured counts at {where}/{route}')
        result.extend(flags)
    return result


def _baseline(refs):
    _keys(refs, PARENTS, 'references')
    totals = {lang: [] for lang in LANGS}
    for parent, ref in refs.items():
        _keys(ref['structured'], GROUPS, parent)
        _keys(ref['installed'], LANGS, parent)
        for group, routes in ref['structured'].items():
            _routes(routes, 'structured', f'{parent}/{group}')
        for lang, panel in ref['installed'].items():
            _keys(panel, GROUPS, f'{parent}/{lang}')
            for group, scores in panel.items():
                where = f'{parent}/{lang}/{group}'
                _keys(scores, ['C'], where)
                totals[lang].extend(_routes(scores['C']['routes'], lang, where, ref['structured'][group]))
    totals['overall'] = totals['en'] + totals['es']
    return {lang: dict(pairs=len(flags), C=sum(flags) / len(flags)) for lang, flags in totals.items()}


def _readout(report, step, families):
    if report['step'] != step or report['split'] != 'val':
        raise ValueError(f'Expected val at step {step}')
    _keys(report['fits'], FITS, f'{step}/fits')
    rows = {}
    for key, (parent, lang, _) in FITS.items():
        fit = report['fits'][key]
        _keys(fit, ['terminal'], key)
        _keys(fit['terminal'], GROUPS, key)
        row = rows[key] = {c: [] for c in CONDITIONS}
        for group in GROUPS:
            where = f'{step}/{key}/{group}'
            panel = fit['terminal'][group]
            _keys(panel, (*CONDITIONS, 'control'), where)
            order = panel['P']['families']
            if (sorted(order) != ['VF'] * 16 + ['VQ'] * 16 or order != families.setdefault(group, order)):
                raise ValueError(f'Inconsistent P families at {where}')
            ref = report['references'][parent]['structured'][group]
            for condition, scores in panel.items():
                flags = _routes(scores['routes'], lang, f'{where}/{condition}', ref)
                if condition in row:
                    row[condition].extend(flags)
    return rows


def _summary(before, after, keys):
    pairs = sum(len(before[k]['P']) for k in keys)
    def rates(rows):
        return {c: sum(sum(rows[k][c]) for k in keys) / pairs for c in CONDITIONS}

    gains = losses = improved = declined = 0
    for key in keys:
        old, new = before[key]['P'], after[key]['P']
        improved += sum(new) > sum(old)
        declined += sum(new) < sum(old)
        for a, b in zip(old, new, strict=True):
            gains += b and not a
            losses += a and not b
    return {'pairs': pairs, '4500': rates(before), '5000': rates(after),
            'P': dict(gains=gains, losses=losses, improved=improved, declined=declined,
                      tied=len(keys) - improved - declined)}


def compare(before, after):
    """Pool pair flags over both decoders; classify change once per parent/language/width."""
    if before['references'] != after['references']:
        raise ValueError('Validation references changed between steps')
    baseline = _baseline(before['references'])
    families = {}
    old = _readout(before, 4500, families)
    new = _readout(after, 5000, families)

    def subset(language=None, width=None):
        keys = [k for k, (_, lang, w) in FITS.items()
                if language in (None, lang) and width in (None, w)]
        return _summary(old, new, keys)

    return dict(split='val', installed=baseline, overall=subset(),
                by_width={str(w): subset(width=w) for w in WIDTHS},
                by_language={lang: subset(lang) for lang in LANGS},
                by_language_width={lang: {str(w): subset(lang, w) for w in WIDTHS} for lang in LANGS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'after', 'output'):
        parser.add_argument(name, type=Path, metavar=name.upper() + '.json')
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
