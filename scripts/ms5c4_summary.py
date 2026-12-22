"""Recompute compact C.4 qualification tables from the saved masks."""
from pathlib import Path
import sys

from .ms5c2_tables import table
from .ms5c4_report import PAIRED, old, read, verify


def tables(data):
    verify(data)
    starts = data['starts']
    yield '## Decision by start\n'
    yield 'Direct and singles show the lowest success count across the five gated metrics. Scope shows the lowest count within each stratum. Worst loss is the largest original-minus-selected retention difference, with gains counted as zero.\n'
    rows = []
    for seed,s in starts.items():
        fam = s['families']
        def floor(key):
            return min(fam[key]['selected']['counts'][k] for k in old.GATED)
        loss = max([0]+[fam[f]['original']['counts'][k]-fam[f]['selected']['counts'][k]
                        for f in old.REGRESSION for k in old.RETENTION])
        scopes = [min(fam['scope']['selected']['strata'][st][k] for k in old.GATED) for st in ('equal','unequal')]
        rows.append([seed,floor('singles'),floor('direct'),min(floor(f) for f in old.COMPARISONS if f!='direct'),
                     *scopes,loss,all(s['controls'].values()),s['passed']])
    yield from table(['Seed','Singles / 22','Direct / 64','Other minimum / 64','Equal / 32','Unequal / 32',
                      'Worst loss / 128','Controls','Pass'], rows)
    yield '## Selected reader by family\n'
    yield ('Totals pool the same assignments across starts for description only. Supplied = answer codes on correct fields. '
           'EN and ES codes use predicted fields. Language arrows report exact generated answers. Both requires both '
           'output languages for the indicated input. A comparison success requires both members. Familiar tasks count items.\n')
    metrics = ('gold','en_codes','es_codes','en_en','en_es','es_en','es_es','en_both','es_both')
    rows=[]
    for f in (*PAIRED,*old.REGRESSION):
        cells=[s['families'][f]['selected'] for s in starts.values()]
        rows.append([f,sum(c['n'] for c in cells),*[sum(c['counts'][k] for c in cells) for k in metrics]])
    yield from table(['Family','N','Supplied','EN codes','ES codes','EN→EN','EN→ES','ES→EN','ES→ES','EN both','ES both'],rows)
    yield '## Language diagnostics on comparison pairs\n'
    rows=[]
    for seed,s in starts.items():
        cells=[s['families'][f]['selected']['counts'] for f in PAIRED]
        for lang in old.LANGS:
            rows.append([seed,lang,*[sum(c[lang+'_'+k] for c in cells) for k in ('facts','query','joint','lookup','codes','both')]])
    yield from table(['Seed','Input','Facts','Query','Both fields','Lookup','Codes','Both outputs'],rows)


if __name__=='__main__':
    print('\n'.join(tables(read(Path(sys.argv[1])))))
