"""Paired CPU comparison of frozen whole-passage and sentence-wise 18B inference."""
import argparse
import json
import platform
import time
from pathlib import Path

import tokenizers
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .ms5_worlds import infer
from .run_ms5a import MANIFEST, WEIGHTS, checked, fingerprint
from .s18b_data import resolve
from .s18b_prepare import LANGS, decode_text, digest, encode_rows, encode_text
from .s18b_schema import SEEDS
from .s18b_system import System, argmax

PRIMARY = ('direct', 'independent', 'edge', 'reconnect', 'mixed')
REGRESSION = ('polarity', 'roles', 'combined', 'sense', 'note', 'day', 'action')


def split(text):
    """Only the controlled period-delimited grammar is in scope."""
    *parts, end = text.strip().split('.')
    if end or not parts or not all(x.strip() for x in parts):
        raise ValueError('expected complete nonempty sentences')
    return [x.strip()+'.' for x in parts]


def segments(tok, texts):
    passages = [split(text) for text in texts]
    ids = [torch.tensor(encode_text(tok, s)) for p in passages for s in p]
    return pad_sequence(ids, batch_first=True), [len(p) for p in passages]


def combine(logits, lengths):
    """Preserve all nonblank records in sentence/slot order. Never truncate."""
    keep = argmax(logits)[:, :, 0] > 1
    result = logits.new_zeros((len(lengths), *logits.shape[1:]))
    rejected = []
    for i, (chunk, mask) in enumerate(zip(logits.split(lengths), keep.split(lengths), strict=True)):
        records = chunk[mask]
        overflow = len(records) > result.shape[1]
        rejected.append(overflow)
        if not overflow:
            result[i, :len(records)] = records
    return result, rejected


class Segmented(nn.Module):
    """Drop-in passage wrapper. The question is never used for composition."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, tokens, question):
        if question:
            return self.encoder(tokens, True)
        sentences, lengths = tokens
        logits, self.overflow = combine(self.encoder(sentences, False), lengths)
        return logits


@torch.inference_mode()
def observe(model, tok, passage, question, lang, segmented):
    key = 'enc_'+lang
    original = model.parts[key]
    wrapper = Segmented(original)
    wires = []
    hook = model.parts['core'].register_forward_pre_hook(lambda _, args: wires.append(args[0]))
    try:
        if segmented:
            model.parts[key] = wrapper.eval()
        start = time.monotonic()
        outputs = model.read(passage, question, lang)
        seconds = time.monotonic()-start
    finally:
        hook.remove()
        model.parts[key] = original
    wire, = wires
    grids = model.codec.unpack_events(wire).tolist()
    overflow = wrapper.overflow if segmented else [False]*len(grids)
    # Overflow rows are blank placeholders for batching, never eligible predictions.
    return [dict(grid=grid, overflow=bad,
                 text={l: None if bad else decode_text(tok, outputs[l][i].tolist()) for l in LANGS})
            for i, (grid, bad) in enumerate(zip(grids, overflow, strict=True))], seconds


def metrics(item, row, labels):
    events = [tuple(labels[v] for v in record) for record in item['grid']]
    facts = [e for e in events[:-1] if e[0]]
    q = events[-1]
    exact = sorted(facts) == sorted(row['facts'])
    ok = not item['overflow']
    query = q == row['query']
    scores = dict(facts=ok and exact, query=query, joint=ok and exact and query,
                  lookup=ok and resolve(facts, q) == row['answer'],
                  both=ok and item['text'] == row['text'],
                  **{l: ok and item['text'][l] == row['text'][l] for l in LANGS})
    if 'transitive' in row:
        scores['path'] = ok and infer(facts, q) == row['transitive']
    return scores


def compare(arms, rows, family, labels):
    paired = family in PRIMARY or family == 'context'
    scores = [[metrics(p, r, labels) for p, r in zip(arm, rows, strict=True)] for arm in arms]
    if len(rows) != 128 or len(scores) != 2:
        raise ValueError('incomplete comparison')
    cell = {}
    for metric in scores[0][0]:
        vectors = [[v[metric] for v in arm] for arm in scores]
        if family == 'context' and metric == 'joint':
            cell['explicit_pronoun'] = [[sum(v[::2]), sum(v[1::2])] for v in vectors]
        if paired:
            vectors = [[a and b for a, b in zip(v[::2], v[1::2])] for v in vectors]
        before, after = vectors
        cell[metric] = [sum(before), sum(after), sum(a and not b for a, b in zip(before, after)),
                        sum(b and not a for a, b in zip(before, after))]
    cell['overflow'] = sum(p['overflow'] for p in arms[1])
    cell['rejected'] = [sum(None in p['text'].values() for p in a) for a in arms]
    return cell


def decision(cells):
    if set(cells) != {*PRIMARY, *REGRESSION, 'context'}:
        raise ValueError('missing family')
    return dict(comparisons=all(cells[f][k][1] >= 52 for f in PRIMARY for k in ('joint', 'path')),
                retention=all(cells[f][k][0]-cells[f][k][1] <= 6 for f in REGRESSION
                              for k in ('joint', 'en', 'es', 'both')))


def inputs(folder):
    from .ms5b_worlds import panels
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    data = panels()
    batches = {}
    for family, rows in data.items():
        batch = encode_rows(rows, manifest['labels'], tok)
        for lang in LANGS:
            batches[family, lang] = (batch['question_'+lang], batch['passage_'+lang],
                                     segments(tok, [row['passage'][lang] for row in rows]))
    return manifest, tok, data, batches


def main(folder, dest):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    manifest, tok, data, batches = inputs(folder)
    result = dict(torch=str(torch.__version__), python=platform.python_version(),
                  tokenizers=tokenizers.__version__, threads=torch.get_num_threads(),
                  worlds=digest(json.dumps(data, sort_keys=True).encode()), starts={})
    files = {s: folder/f'g22-{s}-categorical.pt' for s in SEEDS}
    for seed, file in files.items():
        checked(file, WEIGHTS[seed])
    dest.mkdir(exist_ok=False)
    for seed, file in files.items():
        model = System('categorical', seed, manifest, None).eval()
        model.load_state_dict(torch.load(file, weights_only=True, map_location='cpu')['payload']['model'])
        pins = fingerprint(model)
        details, cells, times = {}, {}, [0., 0.]
        for lang in LANGS:
            details[lang], cells[lang] = {}, {}
            for i, (family, rows) in enumerate(data.items()):
                q, passage, split_input = batches[family, lang]
                arms = [None, None]
                for arm in ((0, 1) if (i+seed) % 2 else (1, 0)):
                    arms[arm], elapsed = observe(model, tok, (passage, split_input)[arm], q, lang, arm)
                    times[arm] += elapsed
                details[lang][family] = arms
                cells[lang][family] = compare(arms, rows, family, model.labels)
        if fingerprint(model) != pins:
            raise ValueError('state changed')
        blob = json.dumps(details, sort_keys=True).encode()
        (dest/f'{seed}.json').write_bytes(blob)
        result['starts'][seed] = dict(cells=cells, seconds=times, sha256=digest(blob),
                                      decision={l: decision(cells[l]) for l in LANGS})
        print('Completed', seed, flush=True)
    result['seconds'] = time.monotonic()-start
    (dest/'summary.json').write_text(json.dumps(result, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    main(args.folder, args.dest)
