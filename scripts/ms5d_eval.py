"""Locked MS5D CPU observations. No fitting, checkpoint choice or gate reduction."""
import io
import json
from pathlib import Path
import platform
import re
import sys
import time

import tokenizers
import torch

from . import ms5c1_eval as ev, train_ms5d as train
from .ms5_worlds import infer
from .ms5c1_plan import pin
from .ms5c1_reduce import keys, require
from .ms5c2_report import write
from .ms5d_design import INDIRECT
from .run_ms5a import MANIFEST, checked, fingerprint
from .s18b_data import resolve
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_rows, source
from .s18b_schema import END, SEEDS, records
from .s18b_system import System

C4_SHA = '83ed15d09b1d6a91bc7a807ffd10d72de0e15454957a994a00f20752443aba49'
FAMILIES = train.FAMILIES
ROUTES = ('reader', 'selected', 'query_only', 'blank')
STATE_KEYS = ('c4', 'reader', 'partners', 'early', 'final', 'selected', 'inputs', 'wires')


def c4_receipt():
    data = json.loads(checked(Path('reports/cognition/ms5c4.json'), C4_SHA))
    require(data['passed'] is True, 'unqualified reader')
    return data['receipt']


def _partners(system):
    return pin({k: v for k, v in fingerprint(system).items() if not k.startswith('parts.core.')})


def readers(folder, encoders, c3):
    receipt = c4_receipt()
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    raw = checked(folder/'tokenizer.json', manifest['tokenizer'])
    tok = tokenizers.Tokenizer.from_str(raw.decode())
    systems, states = {}, {}
    for seed in SEEDS:
        key = str(seed)
        system = ev.language_system(folder, encoders, seed, manifest)
        reader = System('equality', seed, manifest, None).parts['core'].eval().requires_grad_(False)
        name = f'equality-{seed}'
        row = receipt['weights'][name]
        path = (c3/'raw' if (c3/'raw').is_dir() else c3)/f"{name}-{row['step']}.pt"
        state = torch.load(io.BytesIO(checked(path, row['sha256'])), weights_only=True, map_location='cpu')
        reader.load_state_dict(state, strict=True)
        # C.4 fingerprinted the original g22 system and its separately loaded equality core.
        c4 = pin((fingerprint(system), fingerprint(reader)))
        require(c4 == receipt['states'][key], 'C.4 state mismatch')
        system.parts['core'] = reader
        systems[key] = system
        states[key] = dict(c4=c4, reader=pin(fingerprint(reader)), partners=_partners(system))
    return manifest, tok, systems, states


def restore_panel(data):
    keys(data, FAMILIES)
    panel = {}
    for family, rows in data.items():
        require(len(rows) == 128, 'incomplete family')
        restored = []
        for i, row in enumerate(rows):
            facts, query = tuple(map(tuple, row['facts'])), tuple(row['query'])
            answer, order = tuple(row['answer']), row['order']
            n = 3 if family == 'reconnect' else 2
            require(row['family'] == family and len(facts) == n and all(type(j) is int for j in order)
                    and sorted(order) == list(range(n)), 'invalid family or fact order')
            require(resolve(facts, query) == answer and infer(facts, query) == row['transitive']
                    and (answer != (row['transitive'],)) == (family in INDIRECT and i % 2 == 0),
                    'oracle disagreement')
            if i % 2:
                require(query == restored[-1]['query'] and order == restored[-1]['order']
                        and row['group'] == restored[-1]['group'], 'mismatched twins')
            restored.append(dict(row, facts=facts, query=query, answer=answer))
        panel[family] = restored
    return panel


def _sealed(sealed, fit):
    pins = json.loads((sealed/'pins.json').read_bytes())
    data = json.loads((sealed/'confirmation.json').read_bytes())
    require(pins['trainer'] == fit['pins'] and pins['confirmation'] == pin(data), 'sealed pin mismatch')
    return restore_panel(data)


def deletion_fields(rows, index, labels):
    """Delete a logical edge, not a fixed surface position, then repack survivors."""
    ids = {x: i for i, x in enumerate(labels)}
    result = []
    for row in rows[::2]:
        drop = row['order'].index(index)
        facts = [fact for j, fact in enumerate(row['facts']) if j != drop]
        grid = records(facts, row['query'])
        result.append([[ids[x] for x in event] for event in grid])
    return torch.tensor(result, dtype=torch.long)


def _gold(system, fields):
    return ev._codes(system, system.parts['core'](system.codec.events(fields)))


def _decoder_errors(system, tok, rows, codes):
    transitive = torch.tensor([[system.labels.index(r['transitive']), END, 0, 0, 0] for r in rows])
    result = {}
    for key, target in (('reader', codes), ('selected', transitive)):
        wire = system.codec.answers(target)
        result[key] = {}
        for lang in LANGS:
            generated = system.parts['dec_'+lang].decode(wire, BOS, EOS).tolist()
            expected = [r['text'][lang] if key == 'reader' or r['answer'] == (r['transitive'],)
                        else r['transitive'] for r in rows]
            result[key][lang] = sum(decode_text(tok, x) != y for x, y in zip(generated, expected, strict=True))
    return result


def _tensor(t):
    return str(t.dtype), list(t.shape), digest(t.contiguous().numpy().tobytes())


def _inputs(rows, batch):
    return pin([(source(r[field][lang]), _tensor(batch[field+'_'+lang][i]))
                for i, r in enumerate(rows) for field in ('passage', 'question') for lang in LANGS])


def _observe(system, tok, batch, route):
    wires = []

    def capture(module, args):
        wire, = args
        if route == 'query_only':
            require(not wire.valid[:, :-4].any() and not wire.values[:, :-4].any(), 'passage not erased')
        wires.append((_tensor(wire.values), _tensor(wire.valid),
                      _tensor(wire.values[:, -4:]), _tensor(wire.valid[:, -4:])))

    with system.parts['core'].register_forward_pre_hook(capture):
        result, tokens = ev._family(system, tok, batch, route)
    require(len(wires) == 1 + len(LANGS), 'unexpected core calls')
    return result, tokens, wires


def collect(system, cores, tok, panel, batches, expected):
    reader = system.parts['core']
    states = dict(expected, **{k: pin(fingerprint(v)) for k, v in cores.items()})
    inputs = {f: _inputs(rows, batches[f]) for f, rows in panel.items()}
    details = {f: {} for f in panel}
    replay, wires, errors = {}, {}, {}

    def check():
        require(_partners(system) == states['partners'], 'partner drift')
        require(pin(fingerprint(reader)) == states['reader'], 'reader drift')
        require(all(pin(fingerprint(v)) == states[k] for k, v in cores.items()), 'specialist drift')

    def install(core):
        system.parts['core'] = core
        check()

    check()
    try:
        for route, core in (('reader', reader), ('selected', cores['selected']), ('restore', reader),
                            ('query_only', cores['selected']), ('blank', ev.Blank(len(system.labels)).eval())):
            install(core)
            for f, rows in panel.items():
                batch = batches[f]
                obs, tokens, packed = _observe(system, tok, batch, route)
                require(_inputs(rows, batch) == inputs[f], 'input drift')
                if route == 'reader':
                    replay[f], wires[f] = tokens, packed
                elif route == 'query_only':
                    require(all(a[2:] == b[2:] for a, b in zip(packed, wires[f], strict=True)),
                            'erasure changed query')
                else:
                    require(packed == wires[f], 'packed event drift')
                if route == 'restore':
                    require((obs, tokens) == (details[f]['reader'], replay[f]), 'reader replay drift')
                else:
                    details[f][route] = obs
        install(cores['selected'])
        for f, rows in panel.items():
            edges = ('AB', 'BC', 'DE') if f == 'reconnect' else ('AB', 'BC') if f in INDIRECT else ()
            details[f]['deletions'] = {edge: _gold(system, deletion_fields(rows, i, system.labels))
                                       for i, edge in enumerate(edges)}
            errors[f] = _decoder_errors(system, tok, rows, batches[f]['codes'])
        for key in ('early', 'final'):
            install(cores[key])
            for f, batch in batches.items():
                details[f][key] = (dict(gold=details[f]['selected']['gold']) if cores[key] is cores['selected']
                                   else dict(gold=_gold(system, batch['fields'])))
    finally:
        install(reader)
    return details, errors, dict(states, inputs=pin(inputs), wires=pin(wires))


def verify(out, sealed, study):
    """Offline replay of custody checks, without loading any module or running inference."""
    receipt = json.loads((out/'receipt.json').read_bytes())
    started = json.loads((out/'started.json').read_bytes())
    marker = json.loads((sealed/'score-started.json').read_bytes())
    require(marker == started and started['start'] > 0, 'sealed score marker mismatch')
    fit = json.loads((study/'fit.json').read_bytes())
    panel = _sealed(sealed, fit)
    locked = train.selection(fit)
    expected = dict(panel=pin(panel), weights=locked, trainer=fit['pins'], fit=pin(fit))
    require(all(receipt[k] == started[k] == v for k, v in expected.items()), 'lock mismatch')
    require(receipt['restored'] is True and receipt['threads'] == 2 and 0 < receipt['seconds'] <= 600,
            'incomplete or over-budget readout')
    keys(receipt['returns'], [f'{s}.json' for s in SEEDS])
    keys(receipt['states'], locked)
    keys(receipt['decoder_errors'], locked)
    c4 = c4_receipt()
    details = {}
    for key in locked:
        states = receipt['states'][key]
        keys(states, STATE_KEYS)
        require(states['c4'] == c4['states'][key] and all(re.fullmatch('[0-9a-f]{64}', x) for x in states.values()),
                'bad fingerprints')
        name = f'{key}.json'
        details[key] = json.loads(checked(out/name, receipt['returns'][name]))
        keys(details[key], FAMILIES)
        for block in details[key].values():
            keys(block, (*ROUTES, 'early', 'final', 'deletions'))
    return receipt, panel, details


@torch.inference_mode()
def run(action, folder, encoders, c3, study=None, sealed=None, out=None):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    require(action in ('readers', 'preflight', 'score'), 'unknown action')
    manifest, tok, systems, states = readers(folder, encoders, c3)
    if action == 'readers':
        print(json.dumps(dict(tokenizer=manifest['tokenizer'], states=states), sort_keys=True))
        return
    fit = json.loads((study/'fit.json').read_bytes())
    locked = train.lock(study)
    require(locked == train.selection(fit), 'lock changed')
    cores = {}
    for key, step in locked.items():
        steps = dict(early=50000, final=200000, selected=step)
        loaded = {t: train.load_core(study, int(key), t) for t in sorted(set(steps.values()))}
        cores[key] = {k: loaded[t] for k, t in steps.items()}
    require(json.loads((study/'fit.json').read_bytes()) == fit, 'fit changed during restore')
    panel = _sealed(sealed, fit)
    batches = {f: encode_rows(rows, manifest['labels'], tok) for f, rows in panel.items()}
    meta = dict(panel=pin(panel), weights=locked, trainer=fit['pins'], fit=pin(fit))
    if action == 'preflight':
        print('Validated without inference:', meta)
        return
    out.mkdir(exist_ok=False)
    # The seal, unlike the output path, is shared by all attempts. Never remove
    # this exclusive marker, including on interruption or failed restoration.
    started = dict(meta, start=time.time())
    write(sealed/'score-started.json', started)
    write(out/'started.json', started)
    hashes, errors = {}, {}
    for key, system in systems.items():
        details, errors[key], states[key] = collect(system, cores[key], tok, panel, batches, states[key])
        path = out/f'{key}.json'
        write(path, details)
        hashes[path.name] = digest(path.read_bytes())
        if time.monotonic()-start > 600:
            raise TimeoutError('CPU readout cap')
    write(out/'receipt.json', dict(meta, returns=hashes, decoder_errors=errors, states=states,
          restored=True, threads=torch.get_num_threads(), seconds=time.monotonic()-start,
          hardware=platform.processor() or platform.machine(), torch=str(torch.__version__),
          python=platform.python_version(), tokenizers=tokenizers.__version__))


if __name__ == '__main__':
    run(sys.argv[1], *map(Path, sys.argv[2:]))
