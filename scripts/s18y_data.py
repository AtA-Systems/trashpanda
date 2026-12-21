"""18Y: vary the world pool independently of training wording."""
import json
from random import Random

import torch

from .s18_frames import SENSES
from .s18b_data import _event, resolve
from .s18b_schema import records
from .s18b_prepare import digest
from .s18b2_alloc import WORDS
from .s18b2_pilot import pair
from .s18x_data import TASKS, AUX, realize, bind, auxiliary, example

STREAMS = ('A0', 'A2', 'A3', 'A4')


def graphs(world, i):
    task, names, _, _ = world
    if task not in WORDS:
        return pair(world, i)
    rng = Random(f'18y:roles:{task}:{i}')
    persons = rng.sample(names, 4)
    senses = SENSES['study' if task == 'study-noun' else task]
    q = _event('sense', persons[0])
    out = []
    for side in (0, 1):
        values = (side, 1-side, i % 2, 1-i % 2)
        facts = [_event('sense', p, polarity='+', value=senses[v][0])
                 for p, v in zip(persons, values, strict=True)]
        rng.shuffle(facts)
        out.append((records(facts, q), resolve(facts, q)))
    return out


def render(world, i, side, lang, frame, *, other=False, status=None):
    task = world[0]
    if task not in WORDS:
        return realize(world, i, side, lang, frame, other=other, status=status)
    grid, answer = graphs(world, i)[side]
    facts, q = grid[:4], grid[-1]
    if other:
        q = _event('sense', next(e[1] for e in facts if e[-1] != answer[0]))
    second = SENSES['study' if task == 'study-noun' else task][1][0]
    return ([(e, bind(frame[int(e[-1] == second)], e, lang)) for e in facts],
            (q, bind(frame[2], q, lang)))


def pilot(pack, pools):
    ids = {s:i for i,s in enumerate(pack['labels'])}
    data, hashes = {}, {}
    for task, (chosen, _, _) in pools.items():
        rows, codes = [], []
        for i, w in enumerate(chosen['pilot']):
            for grid, answer in graphs(w, i):
                rows.append([[ids[s] for s in e] for e in grid])
                codes.append([ids[answer[0]], 1, 0, 0, 0])
        data[task] = torch.tensor(rows), torch.tensor(codes)
        hashes[task] = [digest(x.numpy().tobytes()) for x in data[task]]
    return data, dict(tensors=hashes, worlds=digest(json.dumps({k:v[0]['pilot'] for k,v in pools.items()}).encode()))


def stream(pools, lang, arm, frames):
    if arm not in STREAMS:
        raise ValueError(arm)
    pool = 2 if arm in ('A3','A4') else 1
    count = 35 if arm in ('A2','A4') else 7
    rng = Random('18y:frame:'+str(count))
    for block in range(3000 if arm == 'A4' else 1000):
        items = [(task, 3*block+j) for task in TASKS[lang] for j in range(3)]
        items += [(task, block) for task in AUX]
        Random(f'18y:order:{block}').shuffle(items)
        for task, i in items:
            status = task == 'status'
            k = 'at' if status else task
            fi, qi = rng.sample(range(count), 2), rng.sample(range(count), 2)
            for side in (0,1):
                for v in (0,1):
                    if task in AUX[:-1]:
                        facts, q = auxiliary(task, i % 1000, lang, side)
                    else:
                        deck = pools[k][1 if status else pool]
                        w = deck[i % len(deck)]
                        bank = frames[k,lang]
                        # Keep event time and transfer manner consistent with the question.
                        pattern = bank[fi[v]] if k in ('study','cook','give') else (
                            *bank[fi[v]][:2], bank[qi[v]][2])
                        facts, q = render(w, i, side, lang, pattern,
                                          status=i%3 if status and side else None)
                    yield task, i, example(facts[::-1] if v else facts, q)


def panel(pools, lang, frames, split, diagnostic=False):
    if split not in ('dev','test'):
        raise ValueError(split)
    for task in TASKS[lang]:
        for edge in 'SH':
            for i, w in enumerate(pools[task][0][split+'-'+edge]):
                for j, surface in enumerate('FLSB' if diagnostic else 'FU'):
                    bank = frames[task,lang]
                    if diagnostic:
                        f = bank[j]
                    else:
                        offset = (2 if split == 'dev' else 6) if j else 0
                        n = 4 if j else 2
                        f = bank[offset+(i//2)%n] if task in ('study','cook','give') else (
                            *bank[offset+(i//2)%n][:2], bank[offset+(i//8)%n][2])
                    base = example(*render(w,i,0,lang,f))
                    changed = example(*render(w,i,1,lang,f))
                    if base['answer'] == changed['answer']:
                        raise ValueError('unchanged pair')
                    yield (task,i,surface+edge,'bag'), (base,changed)
                    if not diagnostic:
                        broad = example(*render(w,i,0,lang,f,other=task!='at',status=i%3 if task=='at' else None))
                        if base['answer'] == broad['answer']:
                            raise ValueError('unchanged broad')
                        yield (task,i,surface+edge,'broad'), (base,broad)
                        yield (task,i,surface+edge,'stable'), (base,example(base['p'][::-1],base['q'][0]))
