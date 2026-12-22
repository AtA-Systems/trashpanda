"""One known lookup: disposable frozen-language diagnostics only. No core forward."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import platform
import time

import tokenizers
import torch

from . import ms5d_eval as prior, s18b_data as data
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import checked, fingerprint
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_rows, encode_text
from .s18b_schema import Codec, END, SEEDS, records
from .s18b_system import argmax, predict_fields

PREFLIGHT = Path('reports/cognition/ms5d-preflight.json')
SHA = 'cff564ec09733cbff0be64b743724413adf26dad80b07b1fac1c11e96a731754'
OBJECTS = ('box', 'key', 'backpack', 'ribbon')
COLORS = ('red', 'blue', 'green', 'white')
KEYS = tuple(product(OBJECTS, COLORS))
ROOMS = ('the kitchen', 'the bedroom')
MEANINGS = (*data._ROOMS, data.f.STATUS['missing'][0])
SHAPES = ('single', 'paired')
EDITS = ('relevant', 'object', 'color')


def query(key):
    return data._event('at', theme=key[0], color=key[1])


def questions(key):
    en, es = data._item(*key)
    return dict(en=f'Which room contains {en}?', es=f'¿En qué cuarto está {es}?')


def probes(shape):
    require(shape in SHAPES, 'unknown shape')
    rows = []
    for (obj, color), room in product(KEYS, ROOMS):
        other = ROOMS[1-ROOMS.index(room)]
        variants = ((obj, color), (OBJECTS[(OBJECTS.index(obj)+1) % len(OBJECTS)], color),
                    (obj, COLORS[(COLORS.index(color)+1) % len(COLORS)]))
        for edit, (x, c) in zip(EDITS, variants, strict=True):
            en, es = data._item(x, c)
            passage = dict(en=f'At present, {en} is in {room}.',
                           es=f'En este momento, {es} está en {data._ES[room]}.')
            facts = [data._event('at', theme=x, color=c, place=room, polarity='+')]
            if shape == 'paired':
                passage['en'] += f' At present, {en} is not in {other}.'
                passage['es'] += f' En este momento, {es} no está en {data._ES[other]}.'
                facts.append(data._event('at', theme=x, color=c, place=other, polarity='-'))
            q = query((obj, color))
            answer = (room if edit == 'relevant' else MEANINGS[-1],)
            require(data.resolve(facts, q) == answer, 'oracle disagreement')
            rows.append(dict(facts=tuple(facts), passage=passage, query=q, question=questions((obj, color)),
                             answer=answer, text=dict(en=answer[0], es=data._ES[answer[0]]), edit=edit))
    return rows


def grid_ids(grids, labels):
    ids = {s: i for i, s in enumerate(labels)}
    return torch.tensor([[[ids[x] for x in event] for event in grid] for grid in grids])


def questions_only(queries):
    fields = queries.new_zeros((len(queries), 8, 8))
    fields[:, -1] = queries[:, 0]
    return fields


def contract(labels, codec):
    rows = probes('single')
    hits = grid_ids([records(r['facts'], r['query']) for r in rows], labels)
    empty = questions_only(hits[:, -1:])
    for ids in (hits, empty):
        require(torch.equal(codec.unpack_events(codec.events(ids)), ids), 'event payload loss')
    # Distinct arguments fit a two-unit sequence; the public decoder has no action tag.
    keys = torch.tensor([[labels.index(o), labels.index(c), END, 0, 0] for o, c in KEYS])
    require(torch.equal(codec.unpack_answers(codec.answers(keys)), keys), 'argument payload loss')
    for n in (0, 8):
        try:
            records(rows[0]['facts'] * n, rows[0]['query'])
        except ValueError:
            continue
        raise ValueError('public fact count changed')
    # Appending an untagged hit and supplying that fact locally produce the same grid.
    r, distractor = rows[:2]
    def append(result):
        return records(distractor['facts'] + result, r['query'])
    require(append(r['facts']) == records((*distractor['facts'], *r['facts']), r['query'])
            and append(()) == records(distractor['facts'], r['query']), 'provenance changed')
    return dict(argument_payloads=len(keys), hit_grids=len(hits), query_only_keys=len(empty.unique(dim=0)),
                public_fact_range=[1, 7], untagged_hit_alias=True, empty_miss_alias=True)


def prepare(folder, encoders, c3):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    baseline = json.loads(checked(PREFLIGHT, SHA))
    manifest, tok, systems, states = prior.readers(folder, encoders, c3)
    require(states == baseline['states'], 'partner mismatch')
    labels = manifest['labels']
    rows = {s: probes(s) for s in SHAPES}
    batches = {s: encode_rows(block, labels, tok) for s, block in rows.items()}
    prompts = list(map(questions, KEYS))
    questions_ = {lang: torch.tensor([encode_text(tok, q[lang]) for q in prompts]) for lang in LANGS}
    lengths = {}
    for lang in LANGS:
        lengths[lang] = dict(question=questions_[lang].size(1))
        for shape, batch in batches.items():
            p = batch['passage_'+lang]
            require(p.ne(0).all() and torch.equal(batch['question_'+lang],
                    questions_[lang].repeat_interleave(6, dim=0)), 'token lengths or query drift')
            lengths[lang][shape] = p.size(1)
    files = [Path(__file__), Path('docs/experiments/cognition-ms5e0.md'), Path('tests/test_ms5e0.py')]
    sources = {p.name: digest(p.read_bytes()) for p in files}
    for name, sha in baseline['sources'].items():
        checked(Path(name), sha)
    frozen = dict(preflight=SHA, sources=sources, panel=pin(rows), states=states, lengths=lengths,
                  contract=contract(labels, systems[str(SEEDS[0])].codec), labels=labels,
                  python=platform.python_version(), torch=str(torch.__version__), tokenizers=tokenizers.__version__)
    return frozen, systems, tok, questions_, batches


def no_core(*args):
    raise RuntimeError('forbidden core invocation')


@torch.inference_mode()
def observe(system, tok, questions, batches, labels):
    before = fingerprint(system)
    codes = torch.tensor([[labels.index(x), END, 0, 0, 0] for x in MEANINGS])
    answers = system.codec.answers(codes)
    require(torch.equal(system.codec.unpack_answers(answers), codes), 'meaning payload loss')
    def unpack(ids):
        return system.codec.unpack_events(system.codec.events(ids)).tolist()
    result = {}
    with system.parts['core'].register_forward_pre_hook(no_core):
        for lang in LANGS:
            enc = system.parts['enc_'+lang]
            q = argmax(enc(questions[lang], True))
            wire = unpack(questions_only(q))
            require(not any(any(row) for grid in wire for row in grid[:-1]), 'phantom premise')
            ids = system.parts['dec_'+lang].decode(answers, BOS, EOS)
            result[lang] = dict(queries=[grid[-1] for grid in wire],
                                decoded=[decode_text(tok, seq) for seq in ids.tolist()])
            for shape, batch in batches.items():
                result[lang][shape] = unpack(argmax(predict_fields(enc, batch['passage_'+lang],
                                                                   batch['question_'+lang])))
    require(fingerprint(system) == before, 'weight drift')
    return result


def summarize(raw, labels):
    require(set(raw) == set(map(str, SEEDS)), 'missing start')
    def event(ids):
        require(len(ids) == 8 and all(type(x) is int and 0 <= x < len(labels) for x in ids), 'invalid field')
        return tuple(labels[i] for i in ids)
    stats = {}
    for seed, block in raw.items():
        require(set(block) == set(LANGS), 'missing language')
        stats[seed] = {}
        for lang, obs in block.items():
            qs = list(map(event, obs['queries']))
            truth = [query(k) for k in KEYS]
            target = [x if lang == 'en' else data._ES[x] for x in MEANINGS]
            cell = dict(questions=sum(x == y for x, y in zip(qs, truth, strict=True)),
                        distinct_keys=len({q[2:4] for q in qs}),
                        meanings=sum(x == y for x, y in zip(obs['decoded'], target, strict=True)),
                        missing=obs['decoded'][-1] == target[-1])
            for shape in SHAPES:
                metrics = defaultdict(list)
                for i, (grid, row) in enumerate(zip(obs[shape], probes(shape), strict=True)):
                    require(len(grid) == 8, 'malformed grid')
                    *facts, q = map(event, grid)
                    facts = [f for f in facts if f[0]]
                    exact = Counter(facts) == Counter(row['facts'])
                    lookup = data.resolve(facts, q)
                    metrics['facts'].append(exact)
                    metrics['query'].append(q == row['query'])
                    metrics['unchanged'].append(q == qs[i//6])
                    metrics['joint'].append(exact and q == row['query'])
                    metrics['lookup'].append(lookup == row['answer'])
                    metrics['need_evidence'].append((lookup == (MEANINGS[-1],)) == (row['edit'] != 'relevant'))
                cell[shape] = {k: dict(rows=sum(v), triples=sum(all(v[i:i+3]) for i in range(0, len(v), 3)),
                                       by_edit={edit: sum(v[j::3]) for j, edit in enumerate(EDITS)})
                               for k, v in metrics.items()}
            stats[seed][lang] = cell
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'probe', 'verify'])
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    if args.mode == 'verify':
        path, = args.paths
        saved = read(path)
        frozen = saved['freeze']
        expected = json.loads(checked(PREFLIGHT, SHA))
        require(frozen['preflight'] == SHA and frozen['states'] == expected['states'], 'partner drift')
        for p in (Path(__file__), Path('docs/experiments/cognition-ms5e0.md'), Path('tests/test_ms5e0.py')):
            checked(p, frozen['sources'][p.name])
        require(contract(frozen['labels'], Codec(len(frozen['labels']))) == frozen['contract'], 'codec drift')
        require(pin({s: probes(s) for s in SHAPES}) == frozen['panel'], 'panel drift')
        require(summarize(saved['raw'], saved['freeze']['labels']) == saved['stats'], 'summary drift')
        print('Verified offline')
        return
    folder, encoders, c3, dest = args.paths
    frozen, systems, tok, questions, batches = prepare(folder, encoders, c3)
    if args.mode == 'freeze':
        dest.mkdir(exist_ok=False)
        write(dest/'freeze.json', frozen)
        print(frozen['lengths'], frozen['contract'])
        return
    require(frozen == read(dest/'freeze.json'), 'freeze drift')
    write(dest/'started.json', dict(start=time.time(), freeze=pin(frozen)))
    start = time.monotonic()
    raw = {}
    for seed, system in systems.items():
        raw[seed] = observe(system, tok, questions, batches, frozen['labels'])
        write(dest/(seed+'.json'), raw[seed])
    elapsed = time.monotonic()-start
    result = dict(freeze=frozen, raw=raw, seconds=elapsed, hardware=platform.machine(), threads=torch.get_num_threads(),
                  stats=summarize(raw, frozen['labels']))
    write(dest/'result.json', result)
    print('CPU seconds', elapsed)


if __name__ == '__main__':
    main()
