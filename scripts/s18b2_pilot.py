"""Pre-training ceiling on reserved gold-graph pairs only, never text panels."""
import json
from random import Random
from statistics import mean

import torch

from .s18_frames import SENSES
from .s18b_data import _event, resolve
from .s18b_prepare import digest
from .s18b_schema import SEEDS, records
from .s18b_system import System, argmax
from .s18b2_alloc import TASKS, WORDS, capacity, old_worlds, pilot_worlds

MANIFEST = '64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8'
FAMILIES = {'location':('at',), 'transfer':('give',), 'pos':('book','cocina'),
            'sense':('study-noun','banco'), 'combined':('study','cook')}


def pair(world, i):
    task,names,items,rooms = world
    rng = Random(f'18202:bindings:{task}:{i}')
    people = rng.sample(names,len(names))
    objs = rng.sample(items,len(items))
    places = rng.sample(rooms,len(rooms))
    results = []
    for side in (0,1):
        facts = []
        if task in WORDS:
            word = 'study' if task=='study-noun' else task
            for p,s in zip(people, (side,1-side,i%2), strict=True):
                facts.append(_event('sense',p,polarity='+',value=SENSES[word][s][0]))
            q = _event('sense',people[0])
        elif task=='give':
            for j,(noun,color) in enumerate(objs):
                facts.append(_event(task,people[j^side],noun,color,people[1^j^side],polarity='+'))
            q = _event(task,theme=objs[0][0],color=objs[0][1])
        else:
            for j in range(2):
                for k,sign in enumerate(('+','-')):
                    place = places[side^j^k]
                    if task=='at':
                        facts.append(_event(task,theme=objs[j][0],color=objs[j][1],place=place,polarity=sign))
                    else:
                        facts.append(_event(task,people[j],place=place,polarity=sign))
            q = (_event(task,theme=objs[0][0],color=objs[0][1]) if task=='at'
                 else _event(task,people[0]))
        answer = resolve(facts,q)
        rng.shuffle(facts)
        results.append((records(facts,q),answer))
    if results[0][1]==results[1][1] or results[0][0][-1]!=results[1][0][-1]:
        raise ValueError('not a changed pair')
    return results


def inputs(pack):
    prior = old_worlds(pack)
    worlds = pilot_worlds(prior)
    data = {}
    index = {word:i for i,word in enumerate(pack['labels'])}
    for task in TASKS:
        fields, gold = [], []
        for i,w in enumerate(worlds[task]):
            for graph,answer in pair(w,i):
                fields.append([[index[v] for v in row] for row in graph])
                gold.append([index[answer[0]],1,0,0,0])
        data[task] = (torch.tensor(fields),torch.tensor(gold))
    return data, dict(capacity=capacity(prior,worlds), worlds=digest(json.dumps(worlds).encode()),
                      prior_keys=len(prior), tensors={k:[digest(x.numpy().tobytes()) for x in v]
                                                     for k,v in data.items()})


def decision(scores):
    if set(scores)!=set(SEEDS) or any(set(row)!=set(TASKS) for row in scores.values()):
        raise ValueError('missing pilot rows')
    families = {f:mean(scores[s][k]/128 for k in tasks for s in SEEDS)
                for f,tasks in FAMILIES.items()}
    macro = mean(families.values())
    return dict(families=families,macro=macro,passed=macro>=.85 and min(families.values())>=.75)


@torch.inference_mode()
def evaluate(pack, data, fetch):
    scores, pins = {}, {}
    for seed in SEEDS:
        model = System('categorical',seed,pack['manifest'],pack['vectors']).eval()
        model.load_state_dict(fetch(seed),strict=True)
        def fingerprint():
            return {k:digest(x.contiguous().numpy().tobytes()) for k,x in model.state_dict().items()}
        pins[seed] = fingerprint()
        scores[seed] = {}
        for task,(fields,gold) in data.items():
            if fields.shape!=(256,8,8) or gold.shape!=(256,5):
                raise ValueError('incomplete inputs')
            wire = model.codec.events(fields)
            if not torch.equal(model.codec.unpack_events(wire),fields):
                raise ValueError('wire mismatch')
            ids = argmax(model.parts['core'](wire))
            answers = model.codec.unpack_answers(model.codec.answers(ids))
            scores[seed][task] = int(answers.eq(gold).all(1).reshape(-1,2).all(1).sum())
        if fingerprint()!=pins[seed]:
            raise ValueError('partner mutation')
    return dict(scores=scores,pins=pins,decision=decision(scores))
