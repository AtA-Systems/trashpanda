"""Freeze and collect the scalar MS5E.1 CPU conformance fixtures. No fitting."""
import argparse
import gzip
import json
from pathlib import Path
import platform
import time

import tokenizers
import torch

from trashpanda.cognition.lookup import Legacy
from . import ms5d_eval as prior, ms5e1_endpoint as endpoint, ms5e1_fixtures as fx, train_ms5d
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import checked, fingerprint
from .s18b_prepare import LANGS, digest, decode_text
from .s18b_system import argmax

INPUTS = {
    'ms5d': '7dd9b7eb63c7ebc2bb1ee52d33a42756e6b002c52dac9d1161ddae503c6898ea',
    'ms5d-preflight': 'cff564ec09733cbff0be64b743724413adf26dad80b07b1fac1c11e96a731754',
    'ms5e0b': '9176f89c41811a0e7156b63e853cd53717751d700eab70216772a9bf2152757d',
}
ROUTES = ('original_reader', 'original_reasoner', 'reader', 'reasoner', 'scripted', 'restored')
LIMIT = 600


def pinned(name):
    return json.loads(checked(Path('reports/cognition')/(name+'.json'), INPUTS[name]))


def sources():
    paths = [Path('scripts/lookup_audit.py'), Path('src/trashpanda/cognition/lookup.py'), Path('src/trashpanda/cognition/interfaces.py'),
             Path('reports/cognition/ms5e1-inventory.json'), Path('docs/experiments/cognition-ms5e1.md'),
             Path('docs/experiments/cognition-ms5e1-run.md'), *Path('scripts').glob('ms5e1*.py'),
             *Path('tests').glob('test_ms5e1*.py')]
    hashes = {str(p): digest(p.read_bytes()) for p in paths}
    for group in (pinned('ms5d-preflight')['sources'], pinned('ms5e0b')['plan']['sources']):
        for path, sha in group.items():
            checked(Path(path), sha)
            hashes[path] = sha
    return hashes


def schedule(rows):
    ids = list(fx.legacy_indices(rows))
    order = {route: ids if route != 'scripted' else list(range(len(rows))) for route in ROUTES}
    tags = [r['tag'] for r in rows]
    restored = order.pop('restored')
    order.update({k: [tags.index(tag)] for k, tag in fx.CHALLENGES.items()})
    order['restored'] = restored
    return order


def expected_states():
    previous = pinned('ms5d')
    states = pinned('ms5d-preflight')['states']
    for seed, state in states.items():
        state['reasoner'] = previous['receipt']['states'][seed]['selected']
    return states


def prepare(folder, encoders, c3, study):
    manifest, tok, systems, states = prior.readers(folder, encoders, c3)
    previous = pinned('ms5d')
    require(previous['passed'] and read(study/'fit.json') == previous['fit'], 'wrong fit')
    lock = train_ms5d.lock(study)
    require(lock == previous['receipt']['weights'], 'selection drift')
    reasoners = {}
    for seed, n in lock.items():
        core = train_ms5d.load_core(study, int(seed), n)
        states[seed]['reasoner'] = pin(fingerprint(core))
        reasoners[seed] = core
    require(states == expected_states(), 'state mismatch')
    rows = fx.cases()
    order = schedule(rows)
    encoded = {lang: [endpoint.inputs(tok, *fx.text(row, lang)) for row in rows] for lang in LANGS}
    plan = dict(manifest=checked(folder/'manifest.json', prior.MANIFEST).decode(),
                codec_text=checked(folder/'tokenizer.json', manifest['tokenizer']).decode(),
                states=states, selection=lock, inputs=INPUTS, sources=sources(), cases=rows,
                order=list(order.items()), tokenizer=manifest['tokenizer'], tokens=encoded,
                labels=manifest['labels'], seconds_cap=LIMIT, threads=2, torch=str(torch.__version__),
                python=platform.python_version(), tokenizers=tokenizers.__version__, hardware=platform.machine())
    return plan, systems, reasoners, tok


def original(system, tok, request):
    ids = endpoint.inputs(tok, *request)
    events, answers = [], []

    def capture(module, args, output):
        events.append(args[0])
        answers.append(argmax(output))

    with system.parts['core'].register_forward_hook(capture):
        tokens = system.read(torch.tensor([ids['passage']]), torch.tensor([ids['question']]), request[2])
    wire, = events
    answer_ids, = answers
    answer = system.codec.answers(answer_ids)
    outputs = {lang: tokens[lang][0].tolist() for lang in LANGS}
    error = None
    if not answer.valid.any():
        error = 'invalid_answer'
    elif any(decode_text(tok, t) is None for t in outputs.values()):
        error = 'invalid_text'
    event = endpoint.wire_hash(wire)
    return dict(tokens=ids, grid=system.codec.unpack_events(wire)[0].tolist(), event=event,
                steps=[dict(event=event, state=dict(kind='initial'))], dispatches=[], version=None,
                answer=endpoint.wire_hash(answer), outputs=outputs, actions=[dict(kind='finish', ids=answer_ids[0].tolist())],
                responses=[], core_calls=len(events), lookups=0, error=error)


def identities(system, reader, reasoner):
    return dict(reader=pin(fingerprint(reader)), reasoner=pin(fingerprint(reasoner)), partners=prior._partners(system))


@torch.inference_mode()
def collect(system, reasoner, tok, rows, dest, deadline):
    reader = system.parts['core']
    observations = {}
    try:
        for name, indices in schedule(rows).items():
            before = identities(system, reader, reasoner)
            if 'core' in system.parts:
                del system.parts['core']
            if name == 'scripted':
                step = fx.Reference(system.codec, system.labels)
            elif name in fx.CHALLENGES:
                step = fx.Shortcut(system.codec, system.labels, name)
            else:
                core = reasoner if 'reasoner' in name else reader
                system.parts['core'] = core
                step = Legacy(core)
            traces = []
            for i in indices:
                for lang in LANGS:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('readout cap')
                    row = rows[i]
                    request = fx.text(row, lang)
                    if name.startswith('original_'):
                        trace = original(system, tok, request)
                    elif 'core' in system.parts:
                        calls = []
                        with system.parts['core'].register_forward_pre_hook(
                                lambda module, args: calls.append(endpoint.wire_hash(args[0]))):
                            trace = endpoint.run(system, tok, step, fx.source(row, system.labels), *request)
                        require(calls == [trace['event']], 'legacy invocation drift')
                    else:
                        trace = endpoint.run(system, tok, step, fx.source(row, system.labels), *request)
                    traces.append(trace)
            block = dict(before=before, after=identities(system, reader, reasoner), traces=traces)
            write(dest/(name+'.json'), block)
            observations[name] = block
    finally:
        system.parts['core'] = reader
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'run'))
    for name in ('folder', 'encoders', 'c3', 'study', 'dest'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    plan, systems, reasoners, tok = prepare(args.folder, args.encoders, args.c3, args.study)
    dest = args.dest
    if args.action == 'freeze':
        dest.mkdir(exist_ok=False)
        write(dest/'freeze.json', plan)
        print(pin(plan), len(plan['cases']), sum(len(ids) for _, ids in plan['order'])*6)
        return
    require(pin(plan) == pin(read(dest/'freeze.json')), 'plan drift')
    write(dest/'started.json', dict(freeze=pin(plan), start=time.time()))
    start = time.monotonic()
    raw = {}
    for seed, system in systems.items():
        target = dest/seed
        target.mkdir()
        raw[seed] = collect(system, reasoners[seed], tok, plan['cases'], target, start+LIMIT)
        print('completed', seed, round(time.monotonic()-start, 2), flush=True)
    seconds = time.monotonic()-start
    require(seconds <= LIMIT, 'over budget')
    result = dict(plan=plan, freeze=pin(plan), raw=raw, seconds=seconds)
    with (dest/'traces.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, sort_keys=True, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
