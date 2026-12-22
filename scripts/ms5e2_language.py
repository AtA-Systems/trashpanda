"""Freeze and collect the retired-key E.2 language gate. No policy fitting or core forward."""
from collections import Counter
from dataclasses import replace
import gzip
import json
from itertools import combinations
from pathlib import Path
import platform
import sys
import time

import tokenizers
import torch
from torch.nn.utils.rnn import pad_sequence

from . import ms5e2_cases as fx, ms5e1_inventory as inv, ms5d_eval as prior
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import checked, fingerprint
from .s18b_prepare import BOS, EOS, LANGS, digest, encode_text
from .s18b_schema import SEEDS
from .s18b_system import argmax

b = fx.b
MEANINGS = (*b.ROOMS, b.MISSING, b.CONFLICT)
CHUNK = 64
LIMIT = 600
ARCHIVE = '7f7274848c1faa4226ba2ec500602f8d18c14df518eab69caf556c7813fa561f'
SYMBOLIC = 'c189abecc335285d1fe2557b214c90a80ebbcdcd5e8a3419560707e5e498843d'


def translate(k, i):
    return (b.OBJECTS[(b.OBJECTS.index(k[0])+i//4) % 4], b.COLORS[(b.COLORS.index(k[1])+i) % 4])


def legal(keys, i, distance):
    require(keys <= set(b.KEYS), 'unexpected key')
    banned = set().union(*(inv.BLOCKED[k] for k in keys))
    for offset in range(8):
        rooms = [b.ROOMS[(i+offset+j) % 8] for j in range(8)]
        for u, v in combinations([r for j,r in enumerate(rooms) if j not in (0, distance)], 2):
            choice = rooms[0], rooms[distance], u, v
            if not any(frozenset(pair) in banned for pair in combinations(choice, 2)):
                return choice
    raise ValueError('no legal four-room bundle')


def panel():
    passages, jobs = [], []
    for i in range(16):
        for g in fx.groups(retired=True):
            used = {translate(k, i) for k in (*g.keys, *g.faults, *(k for pair in g.faults.values() for k in pair))}
            sets = {d: legal(used, i, d) for d in (1, 3)}
            if g.family == 'same_object':
                bare = sets[1]
            for c in fx.cases(g, retired=True):
                family, _, layout, row, position = c.name.split('/')
                rooms = bare if not c.facts else sets[int(layout[0])]
                if c.facts and layout[2] == '1':
                    rooms = (rooms[1], rooms[0], *rooms[2:])
                rename = dict(zip(c.rooms, rooms, strict=True))
                facts = tuple(b.fact(translate(f[2:4], i), rename[f[5]], f[6]) for f in c.facts)
                shift = (i if layout[-1] == '0' else -i) % 6
                facts = facts[shift:] + facts[:shift]
                case = replace(c, name=f'{family}/{i}/{layout}/{row}/{position}', facts=facts,
                               key=translate(c.key, i), rooms=rooms, local=rename.get(c.local, c.local),
                               excluded=tuple(rename[r] for r in c.excluded),
                               foils=tuple((kind, translate(k, i)) for kind,k in c.foils))
                if facts and position == '0':
                    passages.append((case.name.rsplit('/', 1)[0], facts))
                require(not facts or passages[-1] == (case.name.rsplit('/', 1)[0], facts), 'passage join')
                jobs.append((len(passages)-1 if facts else None, case))
    require(len(passages) == len({facts for _, facts in passages}) == 9216 and len(jobs) == 18448, 'panel size')
    return passages, jobs


def inputs(tok, passages, lang):
    q = [encode_text(tok, b.parent.questions(k)[lang]) for k in b.KEYS]
    p = [encode_text(tok, b.render(facts, lang)) for _,facts in passages]
    for start in range(0, len(p), len(fx.TABLE)):
        block = {name.split('/')[-1]: ids for (name,_),ids in zip(
            passages[start:start+12], p[start:start+12], strict=True)}
        words = {name.split('/')[-1]: Counter(b.render(facts, lang).split())
                 for name,facts in passages[start:start+12]}
        for a,d in fx.TWINS:
            require(words[a] == words[d], 'word bag drift')
            require(block[a] != block[d] and Counter(block[a]) == Counter(block[d]), 'token bag drift')
    return {name:pad_sequence([torch.tensor(ids) for ids in rows], batch_first=True)
            for name,rows in [('query', q), ('passage', p)]}


def prepare():
    old = json.loads(gzip.decompress(checked(Path('reports/cognition/ms5e1-traces.json.gz'), ARCHIVE)))['plan']
    symbolic = json.loads(checked(Path('reports/cognition/ms5e2-symbolic.json'), SYMBOLIC))
    sources = json.loads(checked(b.parent.PREFLIGHT, b.parent.SHA))['sources']
    for name, sha in {**sources, **symbolic['sources']}.items():
        checked(Path(name), sha)
    files = ['scripts/ms5e2_language.py', 'scripts/ms5e2_language_report.py', 'tests/test_ms5e2_language.py',
             'docs/experiments/cognition-ms5e2-language.md', 'scripts/ms5e1_inventory.py', 'scripts/ms5e0_review.py']
    tok = tokenizers.Tokenizer.from_str(old['codec_text'])
    passages, jobs = panel()
    batches = {lang:inputs(tok, passages, lang) for lang in LANGS}
    plan = dict(archive=ARCHIVE, symbolic=SYMBOLIC, baseline=b.parent.SHA, chunk=CHUNK, cap=LIMIT,
                sources={path:digest(Path(path).read_bytes()) for path in files},
                panel=pin([(p, vars(c)) for p,c in jobs]), passages=len(passages), queries=len(b.KEYS), jobs=len(jobs),
                versions=sum(1 for _,c in jobs for _ in c.versions()), meanings=MEANINGS,
                states=json.loads(checked(b.parent.PREFLIGHT, b.parent.SHA))['states'],
                inputs={lang:{k:dict(shape=list(t.shape), sha=digest(t.numpy().tobytes()))
                              for k,t in batch.items()} for lang,batch in batches.items()})
    require(plan['versions'] == 217296, 'version count')
    return plan, old, tok, batches, passages, jobs


@torch.inference_mode()
def observe(system, batch, lang, deadline):
    enc = system.parts['enc_'+lang]
    result = {}
    for name, tokens in batch.items():
        rows = result[name] = []
        for chunk in tokens.split(CHUNK):
            require(time.monotonic() < deadline, 'time cap')
            rows.extend(argmax(enc(chunk, name == 'query')).tolist())
    codes = torch.tensor([[system.labels.index(x), 1, 0, 0, 0] for x in MEANINGS])
    result['decoded'] = system.parts['dec_'+lang].decode(system.codec.answers(codes), BOS, EOS).tolist()
    return result


def main():
    action, *paths = sys.argv[1:]
    require(action in ('freeze','run'), 'freeze or run')
    folder, weights, c3, dest = map(Path, paths)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    plan, old, _, batches, _, _ = prepare()
    manifest, tok, systems, states = prior.readers(folder, weights, c3)
    require(states == plan['states'] and manifest['labels'] == old['labels'] and
            tok.to_str() == tokenizers.Tokenizer.from_str(old['codec_text']).to_str(), 'partner drift')
    plan.update(python=platform.python_version(), torch=str(torch.__version__), tokenizers=tokenizers.__version__,
                hardware=platform.machine(), threads=torch.get_num_threads())
    if action == 'freeze':
        dest.mkdir(exist_ok=False)
        write(dest/'freeze.json', plan)
        print(pin(plan), plan['inputs'], plan['versions'])
        return
    require(pin(plan) == pin(read(dest/'freeze.json')), 'freeze drift')
    write(dest/'started.json', dict(start=time.time(), freeze=pin(plan)))
    start = time.monotonic()
    raw = {}
    for seed, system in systems.items():
        cells = raw[seed] = {}
        before = fingerprint(system)
        with system.parts['core'].register_forward_pre_hook(b.parent.no_core):
            for lang in LANGS:
                cells[lang] = observe(system, batches[lang], lang, start+LIMIT)
                write(dest/f'{seed}-{lang}.json', cells[lang])
                print(seed, lang, round(time.monotonic()-start, 2), flush=True)
        require(before == fingerprint(system), 'weight drift')
    seconds = time.monotonic()-start
    require(seconds <= LIMIT, 'over budget')
    with (dest/'raw.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(dict(plan=plan, freeze=pin(plan), raw=raw, seconds=seconds),
                                           sort_keys=True, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
