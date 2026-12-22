"""Derive MS5C.2 paired contrasts and report tables without model access."""
from pathlib import Path
import sys

from .ms5c2_report import ARMS, N, PREFIX, base, read, verify


def paired(before, after, families):
    broken = fixed = 0
    for key in families:
        for a,b in zip(before[key], after[key], strict=True):
            broken += a > b
            fixed += a < b
    return broken, fixed


def table(headings, rows):
    yield '| ' + ' | '.join(headings) + ' |'
    yield '|' + '---|'*len(headings)
    for row in rows:
        yield '| ' + ' | '.join(map(str, row)) + ' |'
    yield ''


def tables(report):
    obs = report['confirmation']
    locked = report['locked']
    families = sorted(report['inventory']['confirmation'])
    policies = ['50k', *ARMS, 'fixed selected', 'decay selected']

    def get(seed, policy):
        name = ('fixed' if policy == '50k' else policy.split()[0]) + f'-{seed}'
        step = PREFIX if policy == '50k' else locked[name]['selected'] if 'selected' in policy else N
        return next(row for row in obs[name] if row['step']==step)

    yield '## Confirmation: same assignments, different schedules\n'
    yield ('Both members must be correct. Each seed sees the same 576 comparisons. '
           'Broken and fixed count changes going from the left policy to the right. '
           'The primary contrast is fixed to decay at 200k.\n')
    contrasts = []
    for left,right in [('fixed','decay'),('50k','fixed'),('50k','decay')]:
        totals = [0]*5
        for seed in base.SEEDS:
            a,b = get(seed,left),get(seed,right)
            broken,fixed = paired(a['masks'], b['masks'], families)
            values = [a['result']['comparisons'], b['result']['comparisons'],broken,fixed,fixed-broken]
            totals = [x+y for x,y in zip(totals,values,strict=True)]
            contrasts.append([f'{left} → {right}',seed,*values])
        contrasts.append([f'{left} → {right}','All',*totals])
    yield from table(['Contrast','Seed','Before','After','Broken','Fixed','Net'], contrasts)
    yield '### Exposure and retention\n'
    yield ('Seen means the two names occurred together as a comparison query during practice, '
           'ignoring order, predicate and answer. Partial means only one member’s query was seen. '
           'Familiar tasks count individual answers. The 50k prefix is counted once.\n')
    rows = []
    for policy in policies:
        scores = [get(seed,policy)['result'] for seed in base.SEEDS]
        def strata(k):
            return '/'.join(str(sum(s['exposure'][k][i] for s in scores)) for i in (0,1))
        rows.append([policy,sum(s['comparisons'] for s in scores),strata('seen'),strata('unseen'),
                     strata('partial'),sum(s['retention'] for s in scores)])
    yield from table(['Policy','Pairs / 1728','Seen','Unseen','Partial','Familiar / 2688'], rows)
    yield '### Comparison families (each out of 192)\n'
    yield from table(['Family',*policies], [[f, *[sum(get(s,p)['result']['counts'][f] for s in base.SEEDS)
                                                    for p in policies]] for f in families])
    yield '### Direct reversal with distractor (out of 64)\n'
    yield from table(['Seed',*policies], [[s, *[get(s,p)['result']['counts']['direct'] for p in policies]]
                                          for s in base.SEEDS])
    yield '## Validation trajectories\n'
    yield ('Macro % weights all 16 families equally. Spread is the range in percentage points over '
           '155–200k; late drop is the largest single-family adjacent decline in that window. '
           'Selection uses validation only. The last column is the selected checkpoint’s **confirmation** '
           'comparison count, not its validation score.\n')
    rows = []
    for name, summary in sorted(locked.items()):
        arm, seed = name.split('-')
        drop = summary['late_drops']['adjacent']
        rows.append([name,*[f"{summary['curve'][i]['macro']:.2f}" for i in (9,19,29,39)],
                     f"{summary['spread']:.2f}",f"{drop['family'] or '—'} {drop['drop_pp']:.2f}",
                     'yes' if summary['stable'] else 'no',summary['selected'],
                     get(seed, arm+' selected')['result']['comparisons']])
    yield from table(['Fit','50k','100k','150k','200k','Spread','Late drop','Stable','Selected','Pairs / 576'],rows)


if __name__ == '__main__':
    report = read(Path(sys.argv[1]))
    verify(report)
    print('\n'.join(tables(report)))
