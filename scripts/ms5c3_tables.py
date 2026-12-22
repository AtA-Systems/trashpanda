"""Recompute MS5C.3 diagnostic tables from masks, not trained models."""
from collections import Counter
from pathlib import Path
import sys

from .ms5c2_tables import paired, table
from .ms5c3_report import ARMS, base, read, require, verify


def audit(probe):
    yield '### A · Same structure, different names\n'
    rows = []
    for name, trace in sorted(probe['results'].items()):
        for step in sorted(trace, key=int):
            cells = trace[step]
            seen, unseen = [], []
            wrong = Counter()
            for key, cell in cells.items():
                mask = cell['mask']
                require(len(mask)==128 and set(mask)<=set('01') and mask.count('0')==sum(cell['wrong'].values()))
                flags = [int(a==b=='1') for a,b in zip(mask[::2],mask[1::2])]
                require(sum(flags)==cell['pairs'])
                (seen if key.endswith('-seen') else unseen).extend(flags)
                if key.endswith('-unseen') and not key.startswith('direct'):
                    wrong.update(cell['wrong'])
            broken = sum(a>b for a,b in zip(seen,unseen,strict=True))
            rows.append([name,step,sum(seen),sum(unseen),broken,broken+sum(unseen)-sum(seen),
                         wrong['name'],wrong['conflict'],wrong['other']])
    yield ('Each exposure column counts complete pairs out of 256. Broken and fixed describe changing '
           'the names from a seen query to an unseen one. Error columns cover only the 384 individual '
           'unseen indirect prompts; each should return “not specified.”\n')
    yield from table(['C.2 reader','Step','Seen','Unseen','Broken','Fixed','Named','Conflict','Other'],rows)


def tables(report):
    obs = report['confirmation']
    locked = report['locked']
    families = sorted(report['inventory']['confirmation'])
    seeds = base.SEEDS

    def get(arm, seed, policy='final'):
        name = f'{arm}-{seed}'
        step = {'early':50000,'final':200000,'selected':locked[name]['selected']}[policy]
        return next(row for row in obs[name] if row['step']==step)

    yield '### Final 200k comparison pairs\n'
    yield ('The same 576 paired cases are evaluated for each start. Broken = correct only on the left, '
           'fixed = correct only on the right. Both members must be exact.\n')
    rows = []
    for left,right in [('original','balanced'),('original','equality'),('balanced','equality')]:
        totals = [0]*5
        for seed in seeds:
            a,b = get(left,seed),get(right,seed)
            broken,fixed = paired(a['masks'],b['masks'],families)
            nums = [a['result']['comparisons'],b['result']['comparisons'],broken,fixed,fixed-broken]
            require(nums[1]-nums[0]==nums[-1])
            totals = [x+y for x,y in zip(totals,nums,strict=True)]
            rows.append([left+' → '+right,seed,*nums])
        rows.append([left+' → '+right,'All',*totals])
    yield from table(['Contrast','Seed','Left','Right','Broken','Fixed','Net'],rows)
    yield '### Exposure and retention\n'
    yield ('Exposure counts how many members of each test pair ask about an unordered pair of names '
           'queried in comparison practice: both, neither or one. Familiar tasks count individual items.\n')
    rows = []
    for arm in ARMS:
        for policy in ('early','final','selected'):
            scores = [get(arm,seed,policy)['result'] for seed in seeds]
            def fraction(key):
                return '/'.join(str(sum(row['exposure'][key][i] for row in scores)) for i in (0,1))
            rows.append([arm,policy,sum(x['comparisons'] for x in scores),fraction('seen'),
                         fraction('unseen'),fraction('partial'),sum(x['retention'] for x in scores)])
    yield from table(['Arm','Policy','Pairs / 1728','Both','Neither','One','Familiar / 2688'],rows)
    yield '### Families at 200k\n'
    yield from table(['Family',*ARMS], [[f,*[sum(get(arm,s)['result']['counts'][f] for s in seeds)
                                            for arm in ARMS]] for f in families])
    yield '### Per-fit diagnostics\n'
    yield ('Direct is out of 64; indirect combines edge, mixed and reconnect out of 192. Both are final '
           'confirmation counts. Spread and stability refer to the last ten validation checks. Selected '
           'is the locked step; the last column is its confirmation score.\n')
    rows = []
    for arm in ARMS:
        for seed in seeds:
            name = f'{arm}-{seed}'
            summary = locked[name]
            c = get(arm,seed)['result']['counts']
            rows.append([name,c['direct'],sum(c[k] for k in ('edge','mixed','reconnect')),
                         f"{summary['spread']:.2f}", 'yes' if summary['stable'] else 'no',summary['selected'],
                         get(arm,seed,'selected')['result']['comparisons']])
    yield from table(['Fit','Direct','Indirect','Spread (pp)','Stable','Selected','Pairs / 576'],rows)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    result, probe = (read(folder/file) for file in ('ms5c3.json','ms5c3-probe.json'))
    verify(result)
    require(probe['panel']==result['inventory']['probe'])
    print('\n'.join(tables(result)))
    print('\n'.join(audit(probe)))
