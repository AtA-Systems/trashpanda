"""One offline, frozen 18B comparison preflight; no training or panel inputs."""
import argparse
import json
import platform
import time
from pathlib import Path

import tokenizers
import torch

from .ms5_worlds import infer, worlds
from .s18b_data import resolve
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import System, argmax

MANIFEST = '64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8'
WEIGHTS = {
    18001: 'b7ef389a1f62e75b198f8728c0a7210297214a3db25690f18ea4c537323d1a09',
    18002: '0d6b46161366a93d9250891c7064fcc3042a408715d73ce56c46f72bfd3db19a',
    18003: '1de784f7bec2cba0adaa4dcbd852f16bd070e6f28bf745ffe496c031cc788dfa',
}


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f'wrong input: {path.name}')
    return data


def prepare(folder):
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    rows = worlds()
    batch = encode_rows(rows, manifest['labels'], tok)
    return manifest, tok, rows, batch


def fingerprint(model):
    return {k: digest(t.contiguous().numpy().tobytes()) for k, t in model.state_dict().items()}


def pairs(values):
    if len(values) != 128:
        raise ValueError('incomplete family')
    return sum(a and b for a, b in zip(values[::2], values[1::2]))


def summarize(records):
    return {key: pairs([row[key] for row in records]) for key in records[0]}


def answer(model, codes):
    return model.codec.unpack_answers(model.codec.answers(codes))


def score(model, tok, rows, batch, language):
    # Observe the actual hard interface without a second encoder or core call.
    wires = []
    hook = model.parts['core'].register_forward_pre_hook(lambda _, args: wires.append(args[0]))
    try:
        outputs = model.read(batch['passage_'+language], batch['question_'+language], language)
    finally:
        hook.remove()
    wire, = wires
    fields = model.codec.unpack_events(wire).tolist()
    records, details = [], []
    for i, (row, grid) in enumerate(zip(rows, fields, strict=True)):
        events = [tuple(model.labels[v] for v in event) for event in grid]
        facts = [e for e in events[:-1] if e[0]]
        query = events[-1]
        direct = resolve(facts, query)
        path = infer(facts, query)
        texts = {l: decode_text(tok, outputs[l][i].tolist()) for l in LANGS}
        exact = sorted(facts) == sorted(row['facts'])
        q = query == row['query']
        records.append(dict(facts=exact, query=q, joint=exact and q, lookup=direct == row['answer'],
                            path=path == row['transitive'], both=texts == row['text'],
                            **{l: texts[l] == row['text'][l] for l in LANGS}))
        details.append(dict(fields=grid, outputs=texts, lookup=direct, path=path))
    return summarize(records), details


@torch.inference_mode()
def evaluate(model, tok, rows, batch):
    gold = batch['codes']
    wire = model.codec.events(batch['fields'])
    if not torch.equal(model.codec.unpack_events(wire), batch['fields']):
        raise ValueError('structure round-trip failed')
    codes = answer(model, argmax(model.parts['core'](wire)))
    # Probe each distinct supplied meaning independently of the reader.
    examples = {r['answer'][0]: r['text'] for r in rows}
    labels = list(examples)
    meanings = torch.tensor([[model.labels.index(x), 1, 0, 0, 0] for x in labels])
    decoded = {}
    for l in LANGS:
        generated = model.parts['dec_'+l].decode(model.codec.answers(meanings), BOS, EOS)
        decoded[l] = {x: decode_text(tok, y) for x, y in zip(labels, generated.tolist(), strict=True)}
    summary = {'decoder_errors': {l: [x for x in labels if decoded[l][x] != examples[x][l]]
                                  for l in LANGS}, 'meanings': len(labels), 'families': {}}
    details = {'gold_predictions': codes.tolist(), 'decoder': decoded, 'routes': {}}
    for start in range(0, 512, 128):
        sl = slice(start, start+128)
        family = rows[start]['family']
        cell = {'structured': pairs(codes[sl].eq(gold[sl]).all(1).tolist())}
        summary['families'][family] = cell
        details['routes'][family] = {}
        for lang in LANGS:
            cell[lang], details['routes'][family][lang] = score(
                model, tok, rows[sl], {k: v[sl] for k, v in batch.items()}, lang)
    return summary, details


def main(folder, dest):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    manifest, tok, rows, batch = prepare(folder)
    models = {}
    for seed in SEEDS:
        file = folder/f'g22-{seed}-categorical.pt'
        checked(file, WEIGHTS[seed])
        state = torch.load(file, weights_only=True, map_location='cpu')
        model = System('categorical', seed, manifest, None).eval()
        model.load_state_dict(state['payload']['model'], strict=True)
        models[seed] = model
    dest.mkdir(exist_ok=False)
    result = dict(torch=str(torch.__version__), python=platform.python_version(),
                  tokenizers=tokenizers.__version__, threads=torch.get_num_threads(),
                  worlds=digest(json.dumps(rows, sort_keys=True).encode()), starts={})
    for seed, model in models.items():
        pins = fingerprint(model)
        summary, details = evaluate(model, tok, rows, batch)
        if pins != fingerprint(model):
            raise ValueError('component mutation')
        data = json.dumps(details, sort_keys=True).encode()
        (dest/f'{seed}.json').write_bytes(data)
        result['starts'][seed] = dict(summary, details_sha256=digest(data))
        print('Completed', seed, flush=True)
    result['seconds'] = time.monotonic()-start
    (dest/'summary.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    main(args.folder, args.dest)
