"""Collect MS5C.1 CPU confirmation observations; no selection or gate reduction."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import platform
import time

import tokenizers
import torch

from . import ms5c1_plan as plan
from .ms5b2_eval import _load
from .ms5c_preflight import language_system
from .run_ms5a import MANIFEST, checked, fingerprint
from .s18b_noise import canonical_ids
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import argmax

PLAN = Path('reports/cognition/ms5c1-plan.json')
TRAINED = ('early', 'final', 'selected')


class Blank(torch.nn.Module):
    """All argmax IDs are PAD. Leave System.read's rejection mask intact."""
    def __init__(self, concepts):
        super().__init__()
        self.concepts = concepts

    def forward(self, wire):
        return wire.values.new_zeros(len(wire.valid), 5, self.concepts)


def _erase_passage(module, args, logits):
    # Encoder.forward(tokens, question): ties resolve to PAD before event packing.
    if not args[1]:
        return torch.zeros_like(logits)


def _codes(model, logits):
    return canonical_ids(argmax(logits), len(model.labels)).tolist()


def observe(model, tok, batch, lang, route):
    calls = []

    def capture(module, args, logits):
        calls.append((args[0], logits))

    with ExitStack() as hooks:
        hooks.enter_context(model.parts['core'].register_forward_hook(capture))
        if route == 'query_only':
            hooks.enter_context(model.parts['enc_'+lang].register_forward_hook(_erase_passage))
        outputs = model.read(batch['passage_'+lang], batch['question_'+lang], lang)
    (wire, logits), = calls
    grids = model.codec.unpack_events(wire).tolist()
    codes = _codes(model, logits)
    tokens = {dst: outputs[dst].tolist() for dst in LANGS}
    if route == 'blank' and (any(map(any, codes)) or any(t.any() for t in outputs.values())):
        raise ValueError('blank answer not rejected')
    items = [dict(grid=grid, codes=code, overflow=False,
                  text={dst: decode_text(tok, tokens[dst][i]) for dst in LANGS})
             for i, (grid, code) in enumerate(zip(grids, codes, strict=True))]
    return items, tokens


def _family(model, tok, batch, route):
    fields = batch['fields']
    if route == 'query_only':
        fields = fields.clone()
        fields[:, :-1].zero_()
    gold = _codes(model, model.parts['core'](model.codec.events(fields)))
    if route == 'blank' and any(map(any, gold)):
        raise ValueError('nonblank supplied-field control')
    result, tokens = dict(gold=gold), {}
    for lang in LANGS:
        result[lang], tokens[lang] = observe(model, tok, batch, lang, route)
    return result, tokens


def _collect(model, tok, panel, batches, states):
    original = model.parts['core']
    before = fingerprint(model)
    details = {key: {} for key in panel}
    replay = {}
    errors = dict.fromkeys(LANGS, 0)
    for key, rows in panel.items():
        batch = batches[key]
        wire = model.codec.answers(batch['codes'])
        for lang in LANGS:
            generated = model.parts['dec_'+lang].decode(wire, BOS, EOS)
            errors[lang] += sum(decode_text(tok, ids) != row['text'][lang]
                                for ids, row in zip(generated.tolist(), rows, strict=True))
        details[key]['original'], replay[key] = _family(model, tok, batch, 'original')

    try:
        core = deepcopy(original)
        for route in (*TRAINED, 'query_only', 'blank'):
            if route in TRAINED:
                core.load_state_dict(states[route], strict=True)
            # Query-only follows selected and keeps that same core installed.
            model.parts['core'] = Blank(len(model.labels)).eval() if route == 'blank' else core
            for key, batch in batches.items():
                details[key][route], _ = _family(model, tok, batch, route)
    finally:
        model.parts['core'] = original
    for key, batch in batches.items():
        if _family(model, tok, batch, 'original') != (details[key]['original'], replay[key]):
            raise ValueError('original output replay failed')
    if fingerprint(model) != before:
        raise ValueError('frozen state changed')
    return details, errors


def _states(cores, pins):
    if set(pins) != {f'{r}-{s}.pt' for r in TRAINED for s in SEEDS}:
        raise ValueError('wrong core inventory')
    states = {seed: {} for seed in SEEDS}
    for seed in SEEDS:
        for route in TRAINED:
            name = f'{route}-{seed}.pt'
            state = _load(cores/name, pins[name])
            if not state or any(t.dtype != torch.float32 or not torch.isfinite(t).all()
                                for t in state.values()):
                raise ValueError(f'invalid core state: {name}')
            states[seed][route] = state
    return states


@torch.inference_mode()
def run(folder, encoders, cores, out):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    pins = json.loads((cores/'pins.json').read_bytes())
    states = _states(cores, pins)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    panel = plan.reserve()[0][1]
    confirmation = plan.pin(panel)
    if confirmation != json.loads(PLAN.read_bytes())['reader'][1]:
        raise ValueError('confirmation drift')
    batches = {key: encode_rows(rows, manifest['labels'], tok) for key, rows in panel.items()}
    out.mkdir(exist_ok=False)
    returns, errors = {}, {}
    for seed in SEEDS:
        model = language_system(folder, encoders, seed, manifest)
        details, errors[str(seed)] = _collect(model, tok, panel, batches, states[seed])
        blob = json.dumps(dict(details=details), separators=(',', ':'), allow_nan=False).encode()
        name = f'{seed}.json'
        (out/name).write_bytes(blob)
        returns[name] = digest(blob)
    receipt = dict(weights=pins, confirmation=confirmation, returns=returns, restored=True,
                   decoder_errors=errors, hardware=platform.processor() or platform.machine(),
                   torch=str(torch.__version__), tokenizers=tokenizers.__version__,
                   python=platform.python_version(), threads=torch.get_num_threads(),
                   seconds=time.monotonic()-start)
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name, label in zip(('folder', 'encoders', 'cores', 'out'), ('INPUT', 'ENCODERS', 'CORES', 'OUT')):
        parser.add_argument(name, type=Path, metavar=label)
    run(**vars(parser.parse_args()))
