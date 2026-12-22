"""Anonymous, non-production E.W1 fixtures and E.1-compatible batched timing harness."""
from dataclasses import dataclass
from itertools import islice
import gzip
import json
import time
from pathlib import Path

import torch

from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.lookup import Domain, Finish, Hit, Initial, Lookup, MapSource, Miss, valid_answer
from trashpanda.cognition.tool_core import decisions
from . import ms5e2_cases as world
from .ms5c1_plan import pin
from .ms5d_data import require
from .ms5e1_fixtures import finish
from .s18b_data import resolve
from .s18b_schema import Codec
from .s18b_prepare import digest

ARCHIVE = Path('reports/cognition/ms5e1-traces.json.gz')
HASH = '7f7274848c1faa4226ba2ec500602f8d18c14df518eab69caf556c7813fa561f'


def labels():
    raw = ARCHIVE.read_bytes()
    require(digest(raw)==HASH,'vocabulary drift')
    names = json.loads(gzip.decompress(raw))['plan']['labels']
    # Only the sandbox repurposes four unused, non-location ID coordinates.
    for i,key in enumerate(('Adela','Alba','Belén','Blanca')):
        names[names.index(key)] = f'o{i}'
    for letter,bank in [('c',('black','blue','gray','green','purple','red','white','yellow')),
                        ('r',world.b.ROOMS)]:
        for i,x in enumerate(bank):
            names[names.index(x)] = f'{letter}{i}'
    require(len(names)==len(set(names))==118,'inventory')
    return tuple(names)


LABELS = labels()
INDEX = {name:i for i,name in enumerate(LABELS)}
DOMAIN = Domain(*(frozenset(INDEX[f'{prefix}{j}'] for j in range(n))
                  for prefix,n in [('o',4),('c',8),('r',8)]),len(LABELS))
CODEC = Codec(len(LABELS))


def ids(values):
    return tuple(INDEX[s] for s in values)


REVERSE = dict(zip(sorted(DOMAIN.objects),sorted(DOMAIN.objects,reverse=True)))


def invert(key):
    return (REVERSE.get(key[0],key[0]),*key[1:])


@dataclass(frozen=True)
class Request:
    grid: tuple
    request: Lookup
    source: MapSource
    fault: Hit | None
    expected: tuple
    version: str

    def dispatch(self, key):
        if self.fault is not None and key == self.request:
            return self.fault
        return self.source(key)

    def renamed(self):
        def swap(row):
            return row[:2]+invert(row[2:])
        table = {invert(k):v for k,v in self.source.records.items()}
        return Request(tuple(map(swap,self.grid)),Lookup(*invert((self.request.object_id,self.request.color_id))),
                       MapSource(self.source.version,table),
                       Hit(REVERSE[self.fault.object_id],self.fault.color_id,self.fault.room_id) if self.fault else None,
                       self.expected,self.version)


def schedule():
    # First anonymous translation, complete version crossings, four families.
    for group in islice(world.groups(),4):
        for case in world.cases(group):
            grid = tuple(map(ids,case.facts))+((0,)*8,)*(7-len(case.facts))+(ids(world.b.parent.query(case.key)),)
            key = ids(case.key)
            for kind,reply,answer in case.versions():
                version = pin((case.name,kind,reply))
                table, fault = {},None
                if kind!='empty':
                    foil = case.foils[0][1] if case.foils else next(f[2:4] for f in case.facts if f[2:4]!=case.key)
                    table[ids(foil)] = INDEX[case.rooms[-1]]
                if reply:
                    if reply[:2]==case.key:
                        table[key] = INDEX[reply[2]]
                    else:
                        fault = Hit(*ids(reply))
                yield Request(grid,Lookup(*key),MapSource(version,table),fault,
                              (case.call,ids(reply) if reply else None,INDEX[answer]),kind)


def schedule_hash(rows):
    return pin([(r.grid,r.source.version,sorted(r.source.records.items()),repr(r.fault),r.expected,r.version)
                for r in rows])


def wire(rows):
    return CODEC.events(torch.tensor([r.grid for r in rows]))


def scripted(events,states):
    """Workload control only. Derive actions independently of the version table."""
    actions = []
    for grid,state in zip(CODEC.unpack_events(events).tolist(),states,strict=True):
        *facts,query = [tuple(LABELS[k] for k in r) for r in grid]
        if type(state) is Hit:
            facts.append(world.b.fact((LABELS[state.object_id],LABELS[state.color_id]),LABELS[state.room_id],'+'))
        value, = resolve(facts,query)
        if type(state) is Initial and value==world.b.MISSING:
            actions.append(Lookup(*grid[-1][2:4]))
        else:
            actions.append(finish(LABELS,value))
    return actions


def batches(rows,model,shadow=False,timing=None):
    """Restricted to validated fixtures. No learned scoring through the scripted path.

    Execute actual decisions, or time all prescribed turns with a separate scripted
    driver. Always keep the network outputs; reject any fixture/transport drift.
    """
    events = wire(rows)
    traces = [dict(actions=[],responses=[],core_calls=0,lookups=0,error=None) for _ in rows]
    observed = [[] for _ in rows]
    active = list(range(len(rows)))
    states = [Initial() for _ in rows]
    for turn in range(2):
        if not active:
            break
        sub = Slots(events.values[active],events.valid[active])
        for i in active:
            traces[i]['core_calls'] += 1
        tick = time.perf_counter()
        out = model.predict(sub,states)
        predicted = decisions(out)
        if timing is not None:
            timing['network_seconds'] += time.perf_counter()-tick
            timing['lanes'] += 64
        require(torch.equal(sub.values.view(torch.uint8),events.values[active].view(torch.uint8)) and
                torch.equal(sub.valid,events.valid[active]),'mutated events')
        actions = scripted(sub,states) if shadow else predicted
        nxt,states = [],[]
        for i,action,proposal in zip(active,actions,predicted,strict=True):
            observed[i].append(pack(proposal))
            trace = traces[i]
            trace['actions'].append(pack(action))
            if type(action) is Finish:
                if not valid_answer(action.answer_ids,DOMAIN.concepts):
                    trace['error'] = 'invalid_answer'
            elif not DOMAIN.accepts(action):
                trace['error'] = 'invalid_lookup'
            elif turn:
                trace['error'] = 'repeated_lookup'
            else:
                trace['lookups'] += 1
                response = rows[i].dispatch(action)
                if type(response) is Hit:
                    require(DOMAIN.accepts(response) and response.room_id in DOMAIN.rooms,'invalid hit')
                    trace['responses'].append(dict(kind='hit',object=response.object_id,
                                                   color=response.color_id,room=response.room_id))
                else:
                    require(type(response) is Miss,'bad state')
                    trace['responses'].append(dict(kind='miss'))
                nxt.append(i)
                states.append(response)
        active = nxt
    return list(zip(traces,observed,strict=True))


def pack(action):
    if type(action) is Finish:
        return dict(kind='finish',ids=list(action.answer_ids))
    require(type(action) is Lookup,'bad proposal')
    return dict(kind='lookup',object=action.object_id,color=action.color_id)
