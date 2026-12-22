"""Anonymous MS5E.W0 capacity bound. Never draw or assign a split."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import platform
import sys
import time

from . import ms5e2_cases as world, ms5e2_symbolic as sym
from .ms5d_data import require

FAMILIES = world.FAMILIES
MODES = ('literal','renamed','unordered')
FILES = sorted(set(sym.SOURCES + ['docs/experiments/cognition-ms5ew.md',
    'docs/experiments/cognition-ms5ew0.md','scripts/ms5ew_capacity.py','tests/test_ms5ew_capacity.py',
    'scripts/ms5d_data.py','scripts/ms5e1_inventory.py']))
ROOT = Path('reports/cognition/ms5ew-capacity.json')
COLORS = {f'c{i}' for i in range(8)}
ROOMS = {f'r{i}' for i in range(8)}


def lock():
    return {p:sha256(Path(p).read_bytes()).hexdigest() for p in FILES}


def normalized(facts, query, unordered):
    objects = tuple(dict.fromkeys([x[0] for x in facts]+[query[0]]))
    ids = range(len(objects))
    best, maps = None, []
    for assignment in permutations(ids) if unordered else (ids,):
        mapping = dict(zip(objects,assignment))
        lines = tuple((mapping[o],*rest) for o,*rest in facts)
        wire = (tuple(sorted(lines)) if unordered else lines, (mapping[query[0]],query[1]))
        if best is None or wire < best:
            best, maps = wire, [mapping]
        elif wire == best:
            maps.append(mapping)
    return best,maps


def extension(reply, maps):
    if reply is None or not maps:
        return reply
    obj, color, room = reply
    return min(m.get(obj,len(m)) for m in maps),color,room


def projection(facts):
    if not facts:
        return ()
    keys = set(x[:2] for x in facts)
    require(len(keys)==3,'three keys')
    # A multiset of the colors attached to each distinct object, ignoring handle names.
    return tuple(sorted(tuple(sorted(c for x,c in keys if x==o)) for o in {x for x,_ in keys}))


def anchor(facts):
    a,b = sorted({int(r[1:]) for _,_,r,_ in facts})
    require((b-a) in (1,3,5,7),'room distance')
    return a if b-a in (1,3) else b


def candidates():
    buckets = defaultdict(list)
    for group in world.groups():
        if not group.keys:
            color = next(iter(group.faults))[1]
            buckets[(),color].append((group,None))
            continue
        for mult,shift in product((1,3),range(8)):
            def rename(key):
                return key[0],f'c{int(key[1][1:])*mult%8}'
            copy = replace(group,keys=tuple(map(rename,group.keys)),
                           faults={rename(q):tuple(map(rename,v)) for q,v in group.faults.items()},
                           rooms=group.rooms[shift:]+group.rooms[:shift])
            start = (group.index+shift)%8
            color = (group.index*mult)%8
            orbit = (group.family,mult,(start-color)%8)
            buckets[projection(copy.keys),start].append((copy,(orbit,color,shift)))
    return buckets


def components(edges,count):
    parts = [{i} for i in range(count)]
    for mask in set(edges):
        hits = [p for p in parts if any(mask & (1<<i) for i in p)]
        require(bool(hits),'edge')
        parts = [p for p in parts if p not in hits]+[set.union(*hits)]
    return sorted(map(len,parts))


def statistics(seen,count):
    out = Counter()
    for (mode,phase),bank in seen.items():
        prefix = f'{mode}/{phase}/'
        out[prefix+'distinct'] = len(bank)
        out[prefix+'shared'] = sum(mask.bit_count()>1 for mask in bank.values())
        out[prefix+'memberships'] = sum(mask.bit_count() for mask in bank.values())
        for size in components(bank.values(),count):
            out[prefix+f'components_size_{size}'] += 1
    return out


def audit_bucket(bucket, groups, witnesses):
    seen = defaultdict(dict)
    counts,versions,failed,slots = Counter(),Counter(),Counter(),Counter()
    family = groups[0].family
    for i,group in enumerate(groups):
        require(group.family==family,'unexpected cross-family collision')
        lost,begin = set(),counts['requests']
        bit = 1<<i
        for case in world.cases(group):
            facts = tuple((x[2],x[3],x[5],x[6]) for x in case.facts)
            require((projection(facts),anchor(facts) if facts else case.key[1])==bucket,'visible invariant drift')
            require(all(x==world.b.fact(x[2:4],x[5],x[6]) for x in case.facts),'omitted field varies')
            matches = [x for x in case.facts if x[2:4]==case.key]
            counts['initial'] += 1
            slots['query',case.key[1]] += 1
            for _,color,room,_ in facts:
                slots['fact_color',color] += 1
                slots['fact_room',room] += 1
            views = (((facts,case.key),None),normalized(facts,case.key,False),normalized(facts,case.key,True))
            extensions = []
            for mode,(wire,maps) in zip(MODES,views):
                bank = seen[mode,'initial']
                bank[wire] = bank.get(wire,0)|bit
                extensions.append((seen[mode,'returned'],wire,maps))
            for kind,reply,target in sym.oracle(case):
                counts['requests'] += 1
                versions[kind] += 1
                if case.call:
                    require(world.b.parent.query(case.key)[2:4]==case.key,'fixed copy')
                    counts['returned'] += 1
                    if reply:
                        slots['reply_color',reply[1]] += 1
                        slots['reply_room',reply[2]] += 1
                    for bank,wire,maps in extensions:
                        key = wire,extension(reply,maps)
                        bank[key] = bank.get(key,0)|bit
                for policy in sym.wrong(case,matches,kind,reply,target):
                    lost.add(policy)
                    if policy not in witnesses:
                        witnesses[policy] = dict(facts=facts,query=case.key,call=case.call,kind=kind,
                                                reply=reply,target=target,edit=case.row)
        require(counts['requests']-begin==sym.SIZES[family],'crossing size')
        failed.update(lost)
    counts['groups'] = len(groups)
    counts['invocations'] = counts['requests']+counts['returned']
    counts.update(statistics(seen,len(groups)))
    return counts,versions,failed,slots


def check_orbit(slots):
    for role in ('query','fact_color','fact_room','reply_color','reply_room'):
        hist = {k:v for (r,k),v in slots.items() if r==role}
        require(set(hist)==(ROOMS if 'room' in role else COLORS) and len(set(hist.values()))==1,'balance '+role)


def audit():
    totals = {scope:{f:Counter() for f in FAMILIES} for scope in ('original','expanded')}
    versions,failed = defaultdict(Counter),defaultdict(Counter)
    witnesses,orbits,coverage = {},defaultdict(Counter),defaultdict(set)
    aliases,version_profiles = {},{}
    triples = defaultdict(set)
    for bucket,items in candidates().items():
        groups = [g for g,_ in items]
        fam = groups[0].family
        counts,kinds,losses,slots = audit_bucket(bucket,groups,witnesses)
        require(len(items)==4 and counts['unordered/initial/components_size_4']==1,'not one connected bucket')
        if fam not in aliases:
            examples = [next(world.cases(g)) for g in groups[:2]]
            initials = [(tuple((x[2],x[3],x[5],x[6]) for x in c.facts),c.key) for c in examples]
            wire, = {normalized(*v,True)[0] for v in initials}
            require(initials[0]!=initials[1],'expected distinct literals')
            aliases[fam] = dict(literal=initials,normalized=wire)
        require(version_profiles.setdefault(fam,kinds)==kinds,'unequal return coverage')
        totals['expanded'][fam].update(counts)
        versions[fam].update(kinds)
        failed[fam].update(losses)
        if fam=='bare':
            totals['original'][fam].update(counts)
            continue
        meta, = {m for _,m in items}
        orbit,color,shift = meta
        triples[fam].add(bucket[0])
        coverage[orbit].add(color)
        orbits[orbit].update(slots)
        if orbit[1]==1 and shift==0:
            totals['original'][fam].update(counts)
    require(len(witnesses)==11,'shortcut count')
    for orbit,slots in orbits.items():
        require(coverage[orbit]==set(range(8)),'color orbit')
        check_orbit(slots)
    balance = {f:Counter(k[2] for k in orbits if k[0]==f) for f in FAMILIES[:-1]}
    require(all(d==Counter({i:2 for i in range(8)}) for d in balance.values()),'offset coverage')
    costs = {scope:{k:sum(c[k] for c in families.values()) for k in
                    ('groups','initial','requests','returned','invocations')} for scope,families in totals.items()}
    require(costs['original']['requests']==434592 and costs['original']['invocations']==836416,'old schedule')
    return dict(totals=totals,costs=costs,canonical_triples={k:len(v) for k,v in triples.items()},
                balanced_orbits_by_room_offset=balance,versions=versions,groups_lost=failed,
                shortcut_witnesses=witnesses,aliases=aliases,fixed_copy_pairs=costs['expanded']['returned'])


def main():
    action,*args = sys.argv[1:]
    require(action in ('freeze','count','verify'),'action')
    sources = lock()
    if action=='freeze':
        dest = Path(args[0])
        dest.mkdir(exist_ok=False)
        (dest/'freeze.json').write_text(json.dumps(sources,sort_keys=True)+'\n')
        return
    if action=='count':
        dest = Path(args[0])
        require(json.loads((dest/'freeze.json').read_bytes())==sources,'drift')
        with (dest/'started.json').open('x') as fh:
            json.dump(dict(start=time.time(),cpu=platform.machine(),python=platform.python_version()),fh)
    else:
        require(json.loads(ROOT.read_bytes())['sources']==sources,'source drift')
    start = time.monotonic()
    result = audit()
    elapsed = time.monotonic()-start
    require(elapsed<=600 and sources==lock(),'budget or source drift')
    raw = (json.dumps(dict(sources=sources,result=result),sort_keys=True,indent=2)+'\n').encode()
    if action=='count':
        with (dest/'result.json').open('xb') as fh:
            fh.write(raw)
        (dest/'seconds').write_text(str(elapsed)+'\n')
    else:
        require(ROOT.read_bytes()==raw,'receipt drift')
    print(elapsed,sha256(raw).hexdigest(),result['costs'])


if __name__=='__main__':
    main()
