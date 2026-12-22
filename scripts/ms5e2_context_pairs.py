"""Retrospective whole-passage transitions, independent of the moving target score."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from . import ms5e2_context as run
from .ms5c1_plan import pin
from .ms5d_data import require
from .run_ms5a import checked

ROOT = Path('reports/cognition')
SHA = '69233461021d8a8184c60b718ef3118d976edf8acc614eace7a047fcb1e35416'
OUTPUT = ROOT/'ms5e2-context-pairs.json'


def audit():
    data = json.loads(gzip.decompress(checked(ROOT/'ms5e2-context.json.gz',SHA)))
    rows,_ = run.panel(run.g.panel()[0])
    require(pin(rows)==data['plan']['panel'],'panel drift')
    labels = run.f.load('ms5e1-traces.json.gz')['plan']['labels']
    cells = {}
    for name,obs in data['raw'].items():
        bad,failures = set(),[]
        for i,((key,facts),record) in enumerate(zip(rows,obs[:len(rows)],strict=True)):
            grid = record[0]
            diff = run.f.raw_differences(facts,grid,labels)
            require(grid[6][0]==0 and all(x[0]==5 for x in diff),'unexpected other slot')
            if diff:
                bad.add(key)
                failures.append(dict(index=i,key=key,fifth=facts[4],changes=diff))
        tables = defaultdict(Counter)
        for key,_ in rows:
            frame,n,p,pos,order,a,c = key
            alt = 'blanket' if frame in run.FRAMES[:2] else 'towel'
            def add(axis,other):
                tables[axis][f'{int(key in bad)}{int(other in bad)}'] += 1
            if pos==5:
                for j in (3,4):
                    add(f'5to{j}',(frame,n,p,j,order,a,c))
            if order=='base':
                for o in ('12','16'):
                    add('base_to_'+o,(frame,n,p,pos,o,a,c))
            if a=='notebook':
                add('target_to_alt',(frame,n,p,pos,order,alt,c))
            if c=='notebook':
                add('other_to_alt',(frame,n,p,pos,order,a,alt))
            if a==c=='notebook':
                add('both_to_alt',(frame,n,p,pos,order,alt,alt))
        cells[name] = dict(transitions=tables,errors=failures)
    return dict(archive=SHA,cells=cells)


if __name__=='__main__':
    raw = (json.dumps(audit(),sort_keys=True,indent=2)+'\n').encode()
    if sys.argv[1:]==['--write']:
        with OUTPUT.open('xb') as out:
            out.write(raw)
    else:
        require(OUTPUT.read_bytes()==raw,'whole-passage audit drift')
