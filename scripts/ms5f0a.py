"""MS5F.0a: scalar, question-only frozen interface screen and model-free replay."""
import argparse
import itertools
import json
import platform
import signal
import time
from pathlib import Path

import tokenizers
import torch

from . import ms5d_eval as prior, ms5e1_endpoint as ep, s18b_data as data
from .ms5c1_plan import pin
from .s18b_prepare import LANGS, digest, encode_text
from .s18b_schema import Codec, END, SEEDS

OBJECTS = ('notebook', 'blanket')
COLORS = ('black', 'yellow')
GROUPS = ('full', 'plain', 'repair')
ANSWERS = [*data.f.ROOMS, data.f.STATUS['missing']]
PROTOCOL = 'docs/experiments/COG-EXP-019F0-protocol.md'
LIMIT = 300


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False)
        f.write('\n')


def turns(lang):
    i = LANGS.index(lang)
    for obj, color in itertools.product(OBJECTS, COLORS):
        item = data._item(obj, color)[i]
        yield 'full', data.f.LOCATION[lang][0][2].format(x=item), obj, color
    for group in GROUPS[1:]:
        for value in (*COLORS, *OBJECTS):
            color = value in COLORS
            en = 'the ' + value + (' one' if color else '')
            es = 'la ' + data._ES[value]
            forms = ((f'And {en}?', f'¿Y {es}?') if group == 'plain' else
                     (f'Sorry, I meant {en}.', f'Perdón, quería decir {es}.'))
            yield group, forms[i], '' if color else value, value if color else ''


def fixtures(tok, labels):
    result = {}
    for i, lang in enumerate(LANGS):
        queries = []
        for group, text, obj, color in turns(lang):
            fields = data._event('at', theme=obj, color=color)
            ids = ep.inputs(tok, None, text, lang)['question']
            queries.append(dict(group=group, text=text, tokens=ids,
                                target=[labels.index(x) for x in fields]))
        check(len({tuple(q['tokens']) for q in queries}) == 12, 'token alias')
        result[lang] = dict(queries=queries, outputs=[
            dict(code=labels.index(pair[0]), text=pair[i],
                 tokens=encode_text(tok, pair[i], output=True)[1:]) for pair in ANSWERS])
    return result


def sources():
    files = [PROTOCOL, 'tests/test_ms5f0a.py', 'src/trashpanda/cognition/interfaces.py']
    files += [f'scripts/{name}.py' for name in (
        'ms5f0a', 'ms5e1_endpoint', 'ms5d_eval', 'ms5c_preflight', 'run_ms5a',
        's18_frames', 's18_synthesis', 's18b_data', 's18b_system', 's18b_schema',
        's18b_noise', 's18b_prepare', 's18b_model', 'ms5c1_plan')]
    return {path: digest(Path(path).read_bytes()) for path in files}


def prepare(args):
    meta = json.loads(prior.checked(args.input / 'manifest.json', prior.MANIFEST))
    raw = prior.checked(args.input / 'tokenizer.json', meta['tokenizer'])
    fixture = fixtures(tokenizers.Tokenizer.from_str(raw.decode()), meta['labels'])
    _, _, systems, states = prior.readers(args.input, args.encoders, args.c3)
    info = Path('/proc/cpuinfo')
    lines = info.read_text().splitlines() if info.exists() else []
    cpu = next((line.split(':', 1)[1].strip() for line in lines
                if line.startswith('model name')), platform.processor())
    for system in systems.values():
        check(not system.training and all(p.device.type == 'cpu' and p.dtype == torch.float32
              and not p.requires_grad for p in system.parameters()), 'frozen FP32 CPU only')
    return dict(sources=sources(), labels=meta['labels'], fixtures=fixture, states=states,
                manifest=prior.MANIFEST, tokenizer=meta['tokenizer'], seconds=LIMIT,
                seeds=list(SEEDS), cpu=cpu, threads=torch.get_num_threads(),
                python=platform.python_version(), torch=str(torch.__version__),
                tokenizers=tokenizers.__version__), systems


def fields_wire(codec, fields):
    return codec.events(torch.tensor([[[0] * 8] * 7 + [fields]]))


def signature(wire):
    return dict(mask=wire.valid[0].tolist(), hashes=ep.wire_hash(wire))


@torch.inference_mode()
def collect(system, fixture):
    result = {lang: dict(raw=[], wires=[], outputs=[]) for lang in LANGS}
    for lang, cell in result.items():
        def observe(module, inputs, logits):
            cell['raw'].append(logits.argmax(-1)[0, 0].tolist())
        handle = system.parts['enc_' + lang].register_forward_hook(observe)
        try:
            for q in fixture[lang]['queries']:
                wire = ep.encode(system, dict(passage=None, question=q['tokens']), lang)
                cell['wires'].append(signature(wire))
        finally:
            handle.remove()
    for answer in fixture['en']['outputs']:
        wire = system.codec.answers(torch.tensor([[answer['code'], END, 0, 0, 0]]))
        check(wire.valid.any(), 'invalid supplied answer')
        for lang, tokens in ep.terminal(system, wire).items():
            result[lang]['outputs'].append(tokens)
    return result


def witness(a, b):
    for old in itertools.product(OBJECTS, COLORS):
        keys = [[row[2] or old[0], row[3] or old[1]] for row in (a, b)]
        if keys[0] != keys[1]:
            return dict(previous=None if a[0] == 'full' else list(old), keys=keys)
    raise ValueError('equivalent updates')


def score(cell, fixture, codec, lang):
    rows = list(turns(lang))
    check(len(cell['raw']) == len(cell['wires']) == len(fixture['queries']) == 12, 'inputs')
    check(len(cell['outputs']) == len(fixture['outputs']) == 9, 'outputs')
    counts = dict.fromkeys(GROUPS, 0)
    collisions = []
    for i, (raw, wire, q) in enumerate(zip(cell['raw'], cell['wires'], fixture['queries'])):
        check(len(raw) == 8 and all(type(x) is int and 0 <= x < len(codec.table) for x in raw), 'fields')
        check(signature(fields_wire(codec, raw)) == wire, 'wire mismatch')
        counts[q['group']] += signature(fields_wire(codec, q['target'])) == wire
        for j in range(i):
            if rows[j][0] == rows[i][0] and cell['wires'][j] == wire:
                collisions.append(dict(pair=[j, i], **witness(rows[j], rows[i])))
    counts['outputs'] = sum(tokens == row['tokens'] for tokens, row in
                            zip(cell['outputs'], fixture['outputs']))
    return dict(counts=counts, collisions=collisions)


def reduce(plan, traces):
    check(set(traces) == set(map(str, SEEDS)), 'missing start')
    codec = Codec(len(plan['labels']))
    cells, parity = {}, {}
    for seed, start in traces.items():
        check(set(start) == set(LANGS), 'missing language')
        for lang in LANGS:
            cells[seed + '-' + lang] = score(start[lang], plan['fixtures'][lang], codec, lang)
        parity[seed] = [a == b for a, b in zip(start['en']['wires'], start['es']['wires'])]
    counts = [c['counts'] for c in cells.values()]
    plain = all(c['full'] == c['plain'] == 4 and c['outputs'] == 9 for c in counts)
    plain = plain and all(all(flags[:8]) for flags in parity.values())
    complete = plain and all(c['repair'] == 4 for c in counts)
    return dict(cells=cells, parity=parity, plain=plain,
                complete=complete and all(all(flags) for flags in parity.values()))


def verify(record):
    plan, traces = record['plan'], record['traces']
    check(record['seal'] == pin([plan, traces, record['timing']]), 'receipt')
    check(plan['sources'] == sources() and record['timing']['seconds'] <= LIMIT, 'source/time')
    check(plan['seeds'] == list(SEEDS) and plan['threads'] == 2, 'execution')
    check(plan['manifest'] == prior.MANIFEST and plan['seconds'] == LIMIT, 'manifest/budget')
    for lang in LANGS:
        fixture = plan['fixtures'][lang]
        for q, (group, text, obj, color) in zip(fixture['queries'], turns(lang), strict=True):
            fields = data._event('at', theme=obj, color=color)
            check((q['group'], q['text']) == (group, text) and
                  q['target'] == [plan['labels'].index(x) for x in fields], 'target')
        for a, pair in zip(fixture['outputs'], ANSWERS, strict=True):
            check(a['text'] == pair[LANGS.index(lang)] and a['code'] == plan['labels'].index(pair[0]), 'answer')
    check(reduce(plan, traces) == record['result'], 'result')
    return record['result']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('freeze', 'run', 'verify'))
    parser.add_argument('path', type=Path)
    for key in ('input', 'encoders', 'c3'):
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.path
    if args.mode == 'verify':
        print(json.dumps(verify(json.loads(root.read_text())), sort_keys=True))
        return
    if args.mode == 'freeze':
        plan, _ = prepare(args)
        root.mkdir(parents=True, exist_ok=False)
        save(root / 'freeze.json', plan)
        print('Frozen:', pin(plan))
        return
    start = time.monotonic()
    signal.alarm(LIMIT)
    wall = time.time()
    frozen = json.loads((root / 'freeze.json').read_text())
    save(root / 'started.json', dict(epoch=wall, plan=pin(frozen)))
    plan, systems = prepare(args)
    check(plan == frozen, 'plan drift')
    traces = {}
    for key, system in systems.items():
        traces[key] = collect(system, plan['fixtures'])
        save(root / f'{key}.json', traces[key])
        check(prior._partners(system) == plan['states'][key]['partners'], 'component drift')
    result = reduce(plan, traces)
    timing = dict(epoch=wall, seconds=time.monotonic() - start)
    record = dict(plan=plan, traces=traces, timing=timing, result=result,
                  seal=pin([plan, traces, timing]))
    save(root / 'record.json', record)
    save(root / 'done.json', dict(seal=record['seal'], seconds=time.monotonic() - start))
    print(timing, result['plain'], result['complete'])


if __name__ == '__main__':
    main()
