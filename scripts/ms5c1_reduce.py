"""Replay MS5C.1 observations without loading a model. Counts are assignments;
errors are individual prompts. vs_* entries are [broken, fixed] assignments.
"""
import json
import math
import re
import sys
from pathlib import Path

import torch

from . import ms5c1_plan as plan
from .ms5a_report import wilson
from .ms5c_worlds import PRIMARY, REGRESSION
from .run_ms5a import MANIFEST, checked
from .run_ms5b1 import metrics
from .s18_frames import STATUS
from .s18b_prepare import LANGS
from .s18b_schema import END, PAD, SEEDS, canonical_ids


CONFIRMATION = '1e3aa5c53dcb9c872d758bd4e2eb2d2ff193555f74f1a1aa8fdf6e4b1ebb650f'
COMPARISONS = (*PRIMARY, *plan.CONTROLS)
FAMILIES = (*COMPARISONS, *REGRESSION)
ROUTES = ('original', 'early', 'final', 'selected', 'query_only', 'blank')
STRATA = {'direct': ('single', 'distractor'), 'scope': ('equal', 'unequal')}
OUTPUTS = ('gold', *(f'{l}_{k}' for l in LANGS for k in ('codes', 'en', 'es')))
RETENTION = (*OUTPUTS, 'en_both', 'es_both')
GATED = ('gold', 'en_codes', 'es_codes', 'en_both', 'es_both')
FIELDS = tuple(f'{l}_{k}' for l in LANGS for k in ('facts', 'query', 'joint', 'lookup'))
ALL = (*RETENTION, *FIELDS)
ERRORS = ('false_refusal', 'conflict_error', 'missing_error', 'unsupported_assertion', 'rejected')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def keys(d, expected):
    require(isinstance(d, dict) and set(d) == set(expected), f'expected keys {expected}')


def bounded(x, n):
    require(type(x) is int and 0 <= x <= n, f'invalid count or ID {x!r}')


def intervals():
    # Same two-sided Wilson score interval and rounding as ms5a_report.wilson.
    def interval(k, n):
        if n == 64:
            return wilson(k)
        z = 1.95996398454
        width = z*math.sqrt(k*(1-k/n) + z*z/4)
        return [round(100*(k + z*z/2 + sign*width)/(n + z*z), 2) for sign in (-1, 1)]
    return {str(n): [interval(i, n) for i in range(n+1)] for n in (32, 64, 128)}


def check_receipt(r):
    require(r['confirmation'] == CONFIRMATION and r['restored'] is True, 'panel or restoration')
    keys(r['weights'], {f'{a}-{s}.pt' for s in SEEDS for a in ROUTES[1:4]})
    keys(r['returns'], {f'{s}.json' for s in SEEDS})
    for sha in (*r['weights'].values(), *r['returns'].values()):
        require(isinstance(sha, str) and re.fullmatch('[0-9a-f]{64}', sha), 'invalid digest')
    keys(r['decoder_errors'], list(map(str, SEEDS)))
    for errors in r['decoder_errors'].values():
        keys(errors, LANGS)
        for value in errors.values():
            bounded(value, 128*len(FAMILIES))
    require(type(r['seconds']) in (int, float) and math.isfinite(r['seconds'])
            and r['seconds'] >= 0, 'invalid duration')


def validate(raw, labels):
    keys(raw, ROUTES)
    codes = []
    for route, obs in raw.items():
        keys(obs, ('gold', *LANGS))
        for seq in obs.values():
            require(isinstance(seq, list) and len(seq) == 128, 'incomplete rows')
        codes.extend(obs['gold'])
        for lang in LANGS:
            for i, item in enumerate(obs[lang]):
                keys(item, ('grid', 'codes', 'text', 'overflow'))
                keys(item['text'], LANGS)
                require(item['overflow'] is False and all(t is None or isinstance(t, str)
                        for t in item['text'].values()), 'invalid generation')
                codes.append(item['codes'])
                grid = item['grid']
                require(isinstance(grid, list) and len(grid) == 8, 'grid length')
                for record in grid:
                    require(isinstance(record, list) and len(record) == 8, 'record length')
                    for x in record:
                        bounded(x, len(labels)-1)
                base = raw['original'][lang][i]['grid']
                expected = [[PAD]*8]*7 + base[-1:] if route == 'query_only' else base
                require(grid == expected, 'changed partner fields or incorrect ablation')
                if item['codes'] == [PAD]*5:
                    require(all(t is None for t in item['text'].values()), 'invalid answer rescued')
    for code in codes:
        require(isinstance(code, list) and len(code) == 5, 'code length')
        for x in code:
            bounded(x, len(labels)-1)
    ids = torch.tensor(codes)
    require(torch.equal(ids, canonical_ids(ids, len(labels))), 'noncanonical code')


def errors(predictions, targets, col):
    missing, conflict = (STATUS[k][col] for k in ('missing', 'conflict'))
    result = dict.fromkeys(ERRORS, 0)
    for p, t in zip(predictions, targets, strict=True):
        result['rejected'] += p is None
        refusal = p in (missing, conflict)
        unsupported = t in (missing, conflict)
        result['false_refusal'] += not unsupported and refusal
        result['unsupported_assertion'] += unsupported and p is not None and not refusal
        result['conflict_error'] += t == conflict and p != t
        result['missing_error'] += t == missing and p != t
    return result


def score(obs, rows, labels, targets):
    vectors, diagnostics = {}, {}

    def codes(key, seq):
        vectors[key] = [p == t for p, t in zip(seq, targets, strict=True)]
        # Preserve multi-unit answers; only a singleton status counts as refusal.
        def classify(p):
            if p[0] == PAD:
                return None
            return labels[p[0]] if p[1] == END else tuple(p)

        pred = [classify(p) for p in seq]
        truth = [classify(t) for t in targets]
        diagnostics[key] = errors(pred, truth, 0)

    codes('gold', obs['gold'])
    for lang in LANGS:
        items = obs[lang]
        codes(lang+'_codes', [p['codes'] for p in items])
        # Do not even compute the transitive diagnostic from MS5B.
        scores = [metrics(p, r, labels) for p, r in zip(items, rows, strict=True)]
        for k in ('facts', 'query', 'joint', 'lookup', 'both', *LANGS):
            vectors[lang+'_'+k] = [s[k] for s in scores]
        for col, out in enumerate(LANGS):
            diagnostics[lang+'_'+out] = errors([p['text'][out] for p in items],
                                                [r['text'][out] for r in rows], col)
    return vectors, diagnostics


def reduce_family(raw, rows, family, labels):
    validate(raw, labels)
    rows = [{k: r[k] for k in ('facts', 'query', 'answer', 'text')} for r in rows]
    index = {s: i for i, s in enumerate(labels)}
    targets = [[*(index[s] for s in r['answer']), END, *([PAD]*(4-len(r['answer'])))] for r in rows]
    strata = {}
    if family in STRATA:
        first, second = STRATA[family]
        size = 1 if family == 'direct' else 4
        mask = [len(r['facts']) == size for r in rows[::2]]
        require(sum(mask) == 32, 'incorrect split')
        strata = {first: mask, second: [not b for b in mask]}
    cells, units = {}, {}
    for route in ROUTES:
        vectors, diag = score(raw[route], rows, labels, targets)
        if family in COMPARISONS:
            vectors = {k: [a and b for a, b in zip(v[::2], v[1::2])] for k, v in vectors.items()}
        units[route] = vectors
        cells[route] = dict(counts={k: sum(v) for k, v in vectors.items()}, errors=diag,
                            strata={s: {k: sum(a and b for a, b in zip(v, mask))
                                        for k, v in vectors.items()} for s, mask in strata.items()})
        for base in ('original', 'early'):
            if base not in units or route == base:
                continue
            pairs = {}
            for k, v in vectors.items():
                before = units[base][k]
                broken = sum(a and not b for a, b in zip(before, v))
                pairs[k] = [broken, broken + sum(v) - sum(before)]
            cells[route]['vs_'+base] = pairs
    return cells


def decision(families, route):
    comparisons = all(families[f][route]['counts'][k] >= (63 if f == 'direct' else 52)
                      for f in COMPARISONS for k in GATED)
    scope = all(families['scope'][route]['strata'][s][k] >= 26
                for s in STRATA['scope'] for k in GATED)
    retention = all(families[f]['original']['counts'][k] - families[f][route]['counts'][k] <= 6
                    for f in REGRESSION for k in RETENTION)
    return dict(comparisons=comparisons and scope, retention=retention)


def summarize(families):
    decisions = {r: decision(families, r) for r in ROUTES}
    controls = dict(query_zero=families['direct']['query_only']['counts']['gold'] == 0,
                    query_fails=not decisions['query_only']['comparisons'],
                    blank_fails=not decisions['blank']['comparisons'],
                    blank_rejected=all(c['blank']['errors'][k]['rejected'] == 128
                                       for c in families.values() for k in OUTPUTS))
    passed = all(controls.values()) and all(decisions['selected'].values())
    return {'families': families, 'decisions': decisions, 'controls': controls, 'pass': passed}


def check_family(family, cells):
    keys(cells, ROUTES)
    n = 64 if family in COMPARISONS else 128
    for route, cell in cells.items():
        counts = cell['counts']
        keys(cell['strata'], STRATA.get(family, ()))
        for table in (counts, *cell['strata'].values()):
            keys(table, ALL)
            for value in table.values():
                bounded(value, n if table is counts else 32)
            for lang in LANGS:
                for joint, left, right in [('both', 'en', 'es'), ('joint', 'facts', 'query')]:
                    a, b, c = (table[lang+'_'+k] for k in (left, right, joint))
                    require(a+b-(n if table is counts else 32) <= c <= min(a, b), 'joint count')
        if cell['strata']:
            for k in ALL:
                require(sum(t[k] for t in cell['strata'].values()) == counts[k], 'stratum total')
        keys(cell['errors'], OUTPUTS)
        for k, errors_ in cell['errors'].items():
            keys(errors_, ERRORS)
            for value in errors_.values():
                bounded(value, 128)
            wrong = errors_['conflict_error'] + errors_['missing_error'] + errors_['false_refusal']
            require(max(wrong, errors_['rejected']) <= 128 - counts[k]*(128//n)
                    and errors_['unsupported_assertion'] <= wrong-errors_['false_refusal'], 'errors')
        for base in ('original', 'early'):
            if route == base or route == 'original':
                continue
            changes = cell['vs_'+base]
            keys(changes, ALL)
            for k, (broken, fixed) in changes.items():
                before = cells[base]['counts'][k]
                bounded(broken, before)
                bounded(fixed, n-before)
                require(before-broken+fixed == counts[k], 'paired changes')
                if k in FIELDS and route != 'query_only':
                    require(not (broken or fixed), 'partner drift')


def verify(report):
    """Check published aggregates and rederive all gates, not raw hash preimages."""
    try:
        _verify(report)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError('malformed MS5C.1 aggregate') from exc


def _verify(report):
    check_receipt(report['receipt'])
    require(report['wilson95'] == intervals(), 'Wilson table')
    keys(report['starts'], list(map(str, SEEDS)))
    for start in report['starts'].values():
        families = start['families']
        keys(families, FAMILIES)
        for f, cells in families.items():
            check_family(f, cells)
        expected = summarize(families)
        for route, flags in expected['decisions'].items():
            for k, flag in flags.items():
                require(start['decisions'][route][k] is flag, 'route decision')
        for k, flag in expected['controls'].items():
            require(start['controls'][k] is flag, 'control decision')
        require(start['pass'] is expected['pass'], 'start decision')
    require(report['pass'] is all(s['pass'] for s in report['starts'].values()), 'overall decision')


def replay(folder, out):
    labels = json.loads(checked(folder/'manifest.json', MANIFEST))['labels']
    receipt = json.loads((out/'receipt.json').read_bytes())
    check_receipt(receipt)
    panel = plan.reserve()[0][1]
    require(plan.pin(panel) == receipt['confirmation'], 'confirmation drift')
    starts = {}
    for seed in SEEDS:
        name = f'{seed}.json'
        raw = json.loads(checked(out/name, receipt['returns'][name]))['details']
        keys(raw, FAMILIES)
        starts[str(seed)] = summarize({f: reduce_family(raw[f], panel[f], f, labels) for f in FAMILIES})
    report = {'receipt': receipt, 'starts': starts, 'wilson95': intervals(),
              'pass': all(s['pass'] for s in starts.values())}
    verify(report)
    return report


if __name__ == '__main__':
    folder, out, dest = map(Path, sys.argv[1:])
    result = replay(folder, out)
    with dest.open('x') as file:
        json.dump(result, file, sort_keys=True, separators=(',', ':'), allow_nan=False)
        file.write('\n')
