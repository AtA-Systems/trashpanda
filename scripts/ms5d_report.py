"""Offline MS5D replay. Never invoke a language partner or a core.

Observation alphabet: W exact named target, M missing, C conflict, X rejection,
O other assertion. On indirect first members W is the reasoner's winner even
when observing the reader. All masks preserve sealed panel order.
"""
import argparse
import json
import re
from pathlib import Path

import torch

from . import ms5d_eval as ev, train_ms5d as train
from .ms5d_data import DOWNSTREAM, SLOTS
from .ms5d_prepare import INVENTORY_SHA
from .ms5_worlds import infer
from .ms5c1_plan import pin
from .ms5c1_reduce import LANGS, OUTPUTS, keys, require
from .ms5c4_report import interval
from .ms5d_design import INDIRECT, PAIRS
from .run_ms5a import MANIFEST, checked
from .run_ms5b1 import metrics
from .s18_frames import STATUS
from .s18b_data import resolve
from .s18b_schema import SEEDS, canonical_ids

FAMILIES = tuple(PAIRS)
STARTS = tuple(map(str, SEEDS))
ROUTES = ('reader', 'selected', 'query_only', 'blank')
FIELDS = tuple(f'{lang}_{k}' for lang in LANGS for k in ('facts', 'query', 'joint', 'lookup', 'path'))
MISSING = STATUS['missing'][0]


def read(path):
    return json.loads(path.read_bytes())


def mask(values):
    return ''.join('1' if x else '0' for x in values)


def check(s, n=128, alphabet='01'):
    require(type(s) is str and len(s) == n and not set(s)-set(alphabet), 'invalid observation mask')


def together(*strings):
    return mask(all(x == '1' for x in t) for t in zip(*strings, strict=True))


def pairs(s):
    check(s)
    return together(s[::2], s[1::2])


def audit(panel):
    """Recheck both supplied oracles on each split, independently of predictions."""
    keys(panel, FAMILIES)
    sides = {}
    for f, rows in panel.items():
        require(len(rows) == 128, 'panel length')
        first = []
        for i, r in enumerate(rows):
            q, facts = r['query'], r['facts']
            a, b = resolve(facts, q), infer(facts, q)
            require(a == tuple(r['answer']) and b == r['transitive'], 'oracle mismatch')
            require((a[0] == MISSING) == (f in INDIRECT) and
                    (b == MISSING) == (f in INDIRECT and i % 2 == 1), 'oracle disagreement')
            if not i % 2:
                require(b in (q[1], q[4]) and q == rows[i+1]['query'], 'twin query')
                first.append(b == q[1])
            elif f not in INDIRECT:
                require((b == rows[i-1]['transitive']) == (f == 'independent'), 'edit polarity')
        require(sum(first) == 32, 'unbalanced answer sides')
        sides[f] = mask(first)
    return sides


def observations(raw, rows, family, labels):
    keys(raw, (*ROUTES, 'early', 'final', 'deletions'))
    require(len(rows) == 128 and all(r['family'] == family for r in rows), 'wrong family')
    winners = [r['transitive'] for r in rows]
    codes = []

    def classify(p, winner, col=0):
        if p is None:
            return 'X'
        if p == STATUS['missing'][col]:
            return 'M'
        if p == STATUS['conflict'][col]:
            return 'C'
        return 'W' if p == winner and winner != MISSING else 'O'

    def encoded(seq, truth):
        require(isinstance(seq, list) and len(seq) == len(truth), 'code count')
        result = []
        for p, winner in zip(seq, truth, strict=True):
            require(isinstance(p, list) and len(p) == 5 and
                    all(type(x) is int and 0 <= x < len(labels) for x in p), 'code shape')
            codes.append(p)
            value = None if not p[0] else labels[p[0]] if p[1] == 1 else tuple(p)
            result.append(classify(value, winner))
        return ''.join(result)

    fields, predictions = {}, {}
    for route in (*ROUTES, 'early', 'final'):
        obs = raw[route]
        keys(obs, ('gold', *LANGS) if route in ROUTES else ('gold',))
        targets = predictions[route] = {'gold': encoded(obs['gold'], winners)}
        if route not in ROUTES:
            continue
        if route == 'query_only':
            require(obs['gold'][::2] == obs['gold'][1::2], 'query-only twin drift')
        for lang in LANGS:
            items = obs[lang]
            require(len(items) == 128, 'item count')
            for i, p in enumerate(items):
                keys(p, ('grid', 'text', 'codes', 'overflow'))
                keys(p['text'], LANGS)
                require(p['overflow'] is False and all(x is None or type(x) is str
                        for x in p['text'].values()), 'overflow or malformed output')
                base = raw['reader'][lang][i]['grid']
                expected = [[0]*8]*7 + base[-1:] if route == 'query_only' else base
                require(p['grid'] == expected and len(expected) == 8 and all(len(rec) == 8 and
                        all(type(x) is int and 0 <= x < len(labels) for x in rec)
                        for rec in p['grid']), 'partner drift or malformed fields')
            targets[lang+'_codes'] = encoded([p['codes'] for p in items], winners)
            for col, dst in enumerate(LANGS):
                targets[lang+'_'+dst] = ''.join(classify(p['text'][dst], w, col)
                                               for p, w in zip(items, winners, strict=True))
            if route == 'reader':
                scores = [metrics(p, r, labels) for p, r in zip(items, rows, strict=True)]
                for k in ('facts', 'query', 'joint', 'lookup', 'path'):
                    fields[lang+'_'+k] = mask(s[k] for s in scores)
    deletions = {k: encoded(v, winners[::2]) for k, v in raw['deletions'].items()}
    ids = torch.tensor(codes)
    require(torch.equal(ids, canonical_ids(ids, len(labels))), 'noncanonical answers')
    return dict(predictions=predictions, fields=fields, deletions=deletions)


def exposure_cells(exposure, rows):
    """Separate permission and actual exposure tables; never discard zero cells."""
    complete = pairs(rows)
    result = {}
    for axis in ('safe', 'asserted'):
        cells = result[axis] = {}
        for count in range(3):
            for asked in (False, True):
                idx = [i for i, r in enumerate(exposure) if r[axis] == count and r['queried'] is asked]
                cells[f'{count}/'+('asked' if asked else 'unasked')] = dict(
                    n=len(idx), pairs=sum(complete[i] == '1' for i in idx),
                    positive_failures=sum(rows[2*i] == '0' for i in idx))
    return result


def counts(rows):
    p = pairs(rows)
    return dict(rows=rows.count('1'), first=rows[::2].count('1'), edited=rows[1::2].count('1'),
                pairs=p.count('1'), mask=p, wilson95=interval(p.count('1'), 64))


def changes(before, after):
    a, b = pairs(before), pairs(after)
    shared = together(a, b).count('1')
    return dict(broken=a.count('1')-shared, fixed=b.count('1')-shared,
                shared_errors=64-a.count('1')-b.count('1')+shared)


def score(pred, target):
    check(pred, alphabet='WMCXO')
    correct = mask(p == t for p, t in zip(pred, target, strict=True))
    errors = dict(rejected=pred.count('X'), wrong_name=0, false_refusal=0, false_assertion=0,
                  conflict=pred.count('C'))
    for p, t in zip(pred, target, strict=True):
        errors['wrong_name'] += t == 'W' and p == 'O'
        errors['false_refusal'] += t == 'W' and p in 'MC'
        errors['false_assertion'] += t == 'M' and p in 'WO'
    return correct, dict(**counts(correct), errors=errors)


def reduce_family(family, obs, sides, exposure):
    indirect = family in INDIRECT
    check(sides, 64)
    require(sides.count('1') == 32, 'side balance')
    keys(obs, ('predictions', 'fields', 'deletions'))
    pred, fields = obs['predictions'], obs['fields']
    keys(pred, (*ROUTES, 'early', 'final'))
    keys(fields, FIELDS)
    for s in fields.values():
        check(s)
    for lang in LANGS:
        require(fields[lang+'_joint'] == together(fields[lang+'_facts'], fields[lang+'_query']),
                'premise/query mask')
    reader = 'M'*128 if indirect else 'W'*128
    reasoner = 'WM'*64 if indirect else reader
    stages, bits, wrong = {}, {}, {}
    for route, values in pred.items():
        keys(values, OUTPUTS if route in ROUTES else ('gold',))
        target = reader if route == 'reader' else reasoner
        stages[route], bits[route] = {}, {}
        for k, s in values.items():
            if indirect:
                require('W' not in s[1::2], 'winner on missing edit')
            bits[route][k], stages[route][k] = score(s, target)
        if route in ROUTES:
            for lang in LANGS:
                for dst in LANGS:
                    require(all(c != 'X' or x == 'X' for c, x in zip(values[lang+'_codes'],
                            values[lang+'_'+dst], strict=True)), 'rescued invalid code')
        if route in ('reader', 'selected'):
            other = reasoner if route == 'reader' else reader
            wrong[route] = {k: score(v, other)[1]['pairs'] for k, v in values.items()}
        bits[route]['all'] = together(*bits[route].values())
        stages[route]['all'] = counts(bits[route]['all'])

    joint = together(bits['reader']['all'], bits['selected']['all'])
    primary = counts(joint)
    primary['sides'] = {k: sum(x == '1' and side == t for x, side in zip(primary['mask'], sides, strict=True))
                        for k, t in [('first', '1'), ('second', '0')]}
    controls = dict(primary=primary['pairs'] >= (63 if family == 'direct' else 52),
                    sides=not indirect or min(primary['sides'].values()) >= 26,
                    query_only=stages['query_only']['gold']['pairs'] <= (44 if family == 'independent' else 0),
                    blank=all(s == 'X'*128 for s in pred['blank'].values()),
                    wrong=not indirect or all(n <= 12 for d in wrong.values() for n in d.values()))
    expected = ('AB', 'BC', 'DE') if family == 'reconnect' else ('AB', 'BC') if indirect else ()
    keys(obs['deletions'], expected)
    deletion, strata = {}, {}
    for edge, s in obs['deletions'].items():
        check(s, 64, 'WMCXO')
        deletion[edge] = dict(abstained=s.count('M'), winners=s.count('W'),
            winner_to_missing=sum(a == 'W' and b == 'M' for a, b in zip(pred['selected']['gold'][::2], s, strict=True)))
    if family == 'reconnect':
        controls['irrelevant'] = deletion['DE']['winners'] >= 52
    if indirect:
        strata = {r: exposure_cells(exposure, bits[r]['gold']) for r in ('early', 'final', 'selected')}
        strata.update(selected_all=exposure_cells(exposure, bits['selected']['all']),
                      primary=exposure_cells(exposure, joint))
    return dict(primary=primary, stages=stages, wrong_installations=wrong, controls=controls,
                fields={k: counts(s) for k, s in fields.items()}, deletions=deletion, exposure=strata,
                reader_to_selected={k: changes(bits['reader'][k], bits['selected'][k]) for k in (*OUTPUTS, 'all')},
                supplied_vs_selected={r: changes(bits[r]['gold'], bits['selected']['gold']) for r in ('early', 'final')})


def trajectory(trace, selected, exposure):
    history = []
    for row in trace:
        counts_ = {f: s.count('1') for f, s in row['masks'].items()}
        history.append(dict(step=row['step'], pairs=counts_, total=sum(counts_.values()), nll=row['nll'],
            exposure={f: exposure_cells(exposure[f], row['rows'][f]) for f in INDIRECT}))
    best, = [r for r in history if r['step'] == selected]
    tied = [r for r in history if r['total'] == best['total']]
    late = [r for r in history if r['step'] >= 155000]
    totals = [r['total'] for r in late]
    ranges = {}
    for f in FAMILIES:
        values = [r['pairs'][f] for r in late]
        ranges[f] = max(values)-min(values)
    spread = (max(totals)-min(totals))*100/320
    declines = [b['step'] for a, b in zip(history, history[1:]) if b['total'] < a['total']]
    snapshots = {name: row['pairs'] for name, row in [('early', history[9]), ('final', history[-1]), ('selected', best)]}
    return dict(history=history, selected=selected, snapshots=snapshots, macro_ties=[r['step'] for r in tied],
                nll_ties=[r['step'] for r in tied if r['nll'] == best['nll']],
                declines=declines, selected_minus_final=best['total']-history[-1]['total'],
                late_range_pp=spread, late_ranges=ranges, stable=spread <= 1 and max(ranges.values()) <= 3)


def check_practice(practice):
    keys(practice, FAMILIES)
    for f, stats in practice.items():
        total = SLOTS.count(f)*10000
        named = total//2 if f in INDIRECT else total
        roles = sorted(set(PAIRS[f][0].replace(' ', '')))
        keys(stats, ('targets', 'groups', 'rows', 'query', 'fact', *('role_'+k for k in roles)))
        targets = dict(left=named//2, right=named//2)
        if named < total:
            targets['missing'] = total-named
        require(stats['targets'] == targets, 'practice targets')
        for k, cell in stats.items():
            if k == 'targets':
                continue
            expected = total*len(PAIRS[f][0].split()) if k == 'fact' else total
            keys(cell, ('total', 'distinct', 'maximum'))
            require(cell['total'] == expected and 1 <= cell['maximum'] <= expected and
                    1 <= cell['distinct'] <= expected and cell['maximum']*cell['distinct'] >= expected,
                    'practice summary')


def custody(data):
    check_practice(data['practice'])
    fit, receipt, pins = data['fit'], data['receipt'], data['pins']
    locked = train.selection(fit)
    keys(pins, ('trainer', 'confirmation', 'validation', 'exposure', 'frequencies', 'inventory', 'downstream'))
    require(receipt['weights'] == locked and receipt['fit'] == pin(fit) and
            pins['trainer'] == fit['pins'] == receipt['trainer'] and pins['validation'] == fit['pins']['validation'] and
            pins['confirmation'] == receipt['panel'] and pins['inventory'] == INVENTORY_SHA and
            pins['downstream'] == DOWNSTREAM and pins['exposure'] == pin(data['exposure']), 'custody mismatch')
    require(receipt['restored'] is True and receipt['threads'] == 2 and 0 < receipt['seconds'] <= 600,
            'restoration or CPU budget')
    keys(receipt['returns'], [s+'.json' for s in STARTS])
    for d in (receipt['states'], receipt['decoder_errors'], data['observations']):
        keys(d, STARTS)
    c4 = ev.c4_receipt()
    for seed in STARTS:
        states = receipt['states'][seed]
        keys(states, ev.STATE_KEYS)
        require(states['c4'] == c4['states'][seed], 'wrong reader')
        for sha in (*states.values(), receipt['returns'][seed+'.json'], pins['confirmation'], pins['frequencies']):
            require(re.fullmatch('[0-9a-f]{64}', sha), 'invalid hash')
        errors = receipt['decoder_errors'][seed]
        keys(errors, FAMILIES)
        for f in FAMILIES:
            keys(errors[f], ('reader', 'selected'))
            for cell in errors[f].values():
                keys(cell, LANGS)
                require(all(type(x) is int and 0 <= x <= 128 for x in cell.values()), 'decoder counts')
        keys(data['observations'][seed], FAMILIES)
        for name, step in [('early', 50000), ('final', 200000)]:
            if locked[seed] == step:
                require(states[name] == states['selected'] and all(o['predictions'][name]['gold'] ==
                        o['predictions']['selected']['gold'] for o in data['observations'][seed].values()),
                        'selected snapshot drift')
    for field in ('sides', 'exposure'):
        keys(data[field], ('validation', 'confirmation'))
        for panel in data[field].values():
            keys(panel, FAMILIES)
    for split, panel in data['exposure'].items():
        for f, rows in panel.items():
            sides = data['sides'][split][f]
            check(sides, 64)
            require(sides.count('1') == 32 and len(rows) == 64, 'panel strata')
            for r in rows:
                keys(r, ('queried', 'safe', 'asserted'))
                a, b = r['asserted'], r['safe']
                require(type(r['queried']) is bool and type(a) is type(b) is int and
                        (0 <= a <= b <= 2 if f in INDIRECT else a == b == -1), 'bad exposure')
    return locked


def summarize(data):
    locked = custody(data)
    starts = {}
    for seed, step in locked.items():
        families = {f: reduce_family(f, data['observations'][seed][f], data['sides']['confirmation'][f],
                    data['exposure']['confirmation'][f]) for f in FAMILIES}
        validation = trajectory(data['fit']['traces'][seed], step, data['exposure']['validation'])
        starts[seed] = dict(families=families, validation=validation,
                            passed=all(all(c['controls'].values()) for c in families.values()))
    return dict(starts=starts, parameters=dict(active=954668, installed=1323138, spare=266326, fitted=266326),
                passed=all(s['passed'] for s in starts.values()))


def verify(data):
    expected = summarize(data)
    require(pin(expected) == pin({k: data[k] for k in expected}), 'incorrect reduction or decision')
    return expected['passed']


def replay(out, sealed, study):
    receipt, panel, raw = ev.verify(out, sealed, study)
    labels = json.loads(checked(study/'manifest.json', MANIFEST))['labels']
    pins = read(sealed/'pins.json')
    validation = read(sealed/'validation.json')
    frequencies = read(sealed/'frequencies.json')
    require(pin(validation) == pins['validation'] and pin(frequencies) == pins['frequencies'], 'sealed input drift')
    keys(frequencies, FAMILIES)
    require(all(type(n) is int and n > 0 for stats in frequencies.values() for counts_ in stats.values()
                for n in counts_.values()), 'invalid practice frequencies')
    practice = {f: {k: v if k == 'targets' else dict(total=sum(v.values()), maximum=max(v.values()),
                distinct=len(v)) for k, v in stats.items()} for f, stats in frequencies.items()}
    sides = dict(confirmation=audit(panel), validation=audit(validation))
    obs = {seed: {f: observations(raw[seed][f], panel[f], f, labels) for f in FAMILIES} for seed in STARTS}
    data = dict(receipt=receipt, fit=read(study/'fit.json'), pins=pins, exposure=read(sealed/'exposure.json'),
                sides=sides, practice=practice, observations=obs)
    return dict(data, **summarize(data))


def markdown(data):
    fit, receipt = data['fit'], data['receipt']
    lines = ['# MS5D · Reader → reasoner → reader', '',
             '**PASS** — reversible swap on this bounded interface.' if data['passed'] else
             '**FAIL** — swap not qualified. C.4 reader qualification is unchanged.', '',
             f"{fit['hardware']}: {fit['seconds']:.1f} s fitting; {receipt['hardware']}: "
             f"{receipt['seconds']:.1f} s confirmation (two threads). Per seed: 954,668 active parameters "
             '(one input encoder, one core, both decoders), 1,323,138 installed bilingually, plus a separate '
             '266,326-parameter spare core. Only the new core was fitted.', '',
             'Both supplied oracles disagree on exactly 192 positives per split. Direct lookup solves '
             '0/64 indirect reasoning pairs per family. Only the locked selection qualifies.', '',
             '## Confirmation', '', 'Counts are complete assignments /64. R and T require every route. '
             'Sides are joint successes /32 by first-member winner position. Q = query-only supplied. '
             'Wilson intervals are descriptive percentages, not pooled across starts or routes.', '',
             '| Seed | Family | T supplied 50k / final / selected | R | T | Joint [95%] | Sides | Q first / pairs | Failed checks |',
             '|---|---|---|---|---|---|---|---|---|']
    for seed, start in data['starts'].items():
        for f in FAMILIES:
            c = start['families'][f]
            p, stages = c['primary'], c['stages']
            supplied = ' / '.join(str(stages[r]['gold']['pairs']) for r in ('early', 'final', 'selected'))
            lo, hi = p['wilson95']
            q = stages['query_only']['gold']
            failed = ', '.join(k for k, ok in c['controls'].items() if not ok) or '—'
            lines.append(f"| {seed} | {f} | {supplied} | {stages['reader']['all']['pairs']} | "
                         f"{stages['selected']['all']['pairs']} | {p['pairs']} [{lo}, {hi}] | "
                         f"{p['sides']['first']} / {p['sides']['second']} | {q['first']} / {q['pairs']} | {failed} |")
    lines += ['', '## Where joint assignments first fail', '',
              'Mutually exclusive losses out of 64, requiring both cores at each successive stage. '
              'The final column counts supplied-meaning decoder errors by target (English / Spanish, each /128).', '',
              '| Seed | Family | Supplied | Predicted fields | Generated text | Decoder R; T |',
              '|---|---|---|---|---|---|']
    for seed, start in data['starts'].items():
        for f in FAMILIES:
            c = start['families'][f]
            stages = c['stages']
            gold = together(*(stages[k]['gold']['mask'] for k in ('reader', 'selected')))
            codes = together(gold, *(stages[k][lang+'_codes']['mask'] for k in ('reader', 'selected') for lang in LANGS))
            errors = receipt['decoder_errors'][seed][f]
            decoder = '; '.join(' / '.join(str(errors[k][lang]) for lang in LANGS) for k in ('reader', 'selected'))
            lines.append(f"| {seed} | {f} | {64-gold.count('1')} | {gold.count('1')-codes.count('1')} | "
                         f"{codes.count('1')-c['primary']['pairs']} | {decoder} |")
    lines += ['', '## Premise deletion', '', 'AB and BC: missing / winner→missing out of 64 (diagnostic only). '
              'DE: retained winners /64 (gate ≥52).', '', '| Seed | Family | AB | BC | DE |', '|---|---|---|---|---|']
    for seed, start in data['starts'].items():
        for f in INDIRECT:
            d = start['families'][f]['deletions']
            values = [f"{d[k]['abstained']} / {d[k]['winner_to_missing']}" for k in ('AB', 'BC')]
            lines.append(f"| {seed} | {f} | {' | '.join(values)} | {d['DE']['winners'] if 'DE' in d else '—'} |")
    lines += ['', '## Validation', '', 'Late stability (155–200k) is descriptive, not evidence of convergence. '
              'Counts are supplied complete pairs across five equal-sized families.', '']
    for seed, start in data['starts'].items():
        v = start['validation']
        scores = ' / '.join(str(sum(v['snapshots'][k].values())) for k in ('early', 'final', 'selected'))
        lines.append(f"- {seed}: 50k / final / selected: {scores} of 320. Selected {v['selected']}; "
                     f"{len(v['macro_ties'])} macro leaders; "
                     f"final trails by {v['selected_minus_final']}/320; late range {v['late_range_pp']:.3f} pp, "
                     f"largest family range {max(v['late_ranges'].values())} pairs; stable: {v['stable']}.")
    lines += ['', 'The companion JSON retains masks, route errors, wrong installations, decoder and field controls, '
              'paired changes, practice summaries and exposure tables including zero cells. Exposure keys count '
              'safe or actually asserted bridges (0–2), crossed with query practice. These are not randomized strata. '
              'Query-only first-member constant-side reference: 32/64. No inference beyond these templates.', '']
    return '\n'.join(lines)


def build(out, sealed, study, dest):
    require(dest.suffix == '.json', 'expected a JSON destination')
    data = replay(out, sealed, study)
    verify(data)
    dest.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n')
    dest.with_suffix('.md').write_text(markdown(read(dest)))
    return data['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'verify'))
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    if args.mode == 'build':
        passed = build(*args.paths)
    else:
        report, *inputs = args.paths
        data = read(report)
        passed = verify(data)
        require(report.with_suffix('.md').read_text() == markdown(data), 'markdown drift')
        if inputs:
            require(pin(data) == pin(replay(*inputs)), 'raw replay mismatch')
    print('Qualified:', passed)
