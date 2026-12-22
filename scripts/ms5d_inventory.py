"""Account for admissible practice roles without drawing or scoring any MS5D cases."""
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path
import sys

from . import ms5c2_data, ms5c3_data, ms5c4_data
from .ms5c1_plan import pin, reserve
from .ms5c1_prepare import PLAN, PLAN_SHA
from .ms5c1_probe import disposable
from .ms5c2_report import read, write
from .ms5c4_inventory import report
from .ms5d_design import data, reconnect_candidates
from .run_ms5a import checked
from .s18_frames import NAMES


def forbidden():
    plan = json.loads(checked(PLAN,PLAN_SHA))
    _,swap,excluded = reserve()
    if pin(swap)!=plan['downstream'] or pin(sorted(excluded))!=plan['exclusions']:
        raise ValueError('reservation drift')
    used = set(excluded)
    def add(panel):
        groups = [r['group'] for f,rows in panel.items() if f not in ms5c2_data.REGRESSION for r in rows[::2]]
        if len(groups)!=len(set(groups)) or not used.isdisjoint(groups):
            raise ValueError('comparison group collision')
        used.update(groups)
    add(disposable())
    for panel in ms5c2_data.panels():
        add(panel)
    probe = set(report('ms5c3-probe')['groups'])
    if not used.isdisjoint(probe):
        raise ValueError('C.3 probe collision')
    used.update(probe)
    for panel in ms5c3_data.panels(probe):
        add(panel)
    panel = ms5c4_data.panel()
    if pin(panel)!=read(Path('reports/cognition/ms5c4.json'))['receipt']['panel']:
        raise ValueError('C.4 panel drift')
    add(panel)
    return used


def disjoint():
    ordered = [p for edge in data.data._PAIRS for p in permutations(edge)]
    for a,c in ordered:
        for b,d in ordered:
            if len({a,b,c,d})==4:
                yield a,b,c,d


def populations():
    yield 'direct_independent',disjoint(),('AC','BD')
    yield 'edge_mixed',(p for t in data._TRIANGLES for p in permutations(t)),('AB','BC')
    yield 'reconnect',reconnect_candidates(),('AB','BC','DE','DC','BE')


def audit_pool(candidates,edges,excluded):
    groups = defaultdict(list)
    for names in candidates:
        groups[data._group(names)].append(names)
    total = len(groups)
    for g in excluded:
        groups.pop(g,None)
    if not groups:
        raise ValueError('empty training pool')
    mass = {k:Counter() for k in ('participant','query_name','query_pair','fact_pair')}
    for roles in groups.values():
        w = 1/(len(groups)*len(roles))
        for names in roles:
            role = dict(zip('ABCDE',names))
            def pair(edge):
                return data._group(role[k] for k in edge)
            for n in names:
                mass['participant'][n] += w/len(names)
            for k in 'AC':
                mass['query_name'][role[k]] += w/2
            mass['query_pair'][pair('AC')] += w
            for edge in edges:
                mass['fact_pair'][pair(edge)] += w/len(edges)
    def stats(c):
        return dict(support=len(c),max_share=round(max(c.values()),6),
                    effective=round(1/sum(v*v for v in c.values()),2))
    return dict(groups_before=total,groups=len(groups),assignments=sum(map(len,groups.values())),
                missing_query_names=sorted(set(NAMES)-mass['query_name'].keys()),
                concentration={k:stats(c) for k,c in mass.items()})


def inventory():
    excluded = forbidden()
    return dict(excluded=len(excluded),digest=pin(sorted(excluded)),
                pools={k:audit_pool(c,e,excluded) for k,c,e in populations()})


if __name__=='__main__':
    result = inventory()
    path = Path(sys.argv[1])
    if path.exists():
        if read(path)!=result:
            raise ValueError('practice inventory drift')
    else:
        write(path,result)
    print(json.dumps(result,indent=2))
