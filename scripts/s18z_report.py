"""One CPU readout of released 18Z snapshots; no selection or training code."""
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .s18b_data import _ES
from .s18b_noise import canonical_ids
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest
from .s18b_system import System, argmax
from .s18x_eval import _facts
from .s18x_report import KINDS, PANELS, TASKS, pins
from .s18z_graph import Reader, SHAPES, predict
from .s18z_stats import ARMS, FAMILIES, STARTS, analyze

SEEDS = tuple(map(int, STARTS))
SNAPSHOTS = ('5k', '15k', '30k', 'work', 'selected', 'stop')
DIAG = tuple(s+e for s in 'FLSB' for e in 'SH')
GRIDS = {'main': (PANELS, KINDS), 'diag': (DIAG, ('bag',))}


def _state_hash(state):
    rows = []
    for name, x in sorted(state.items()):
        if x.device.type != 'cpu' or (x.is_floating_point() and
                (x.dtype != torch.float32 or not torch.isfinite(x).all())):
            raise ValueError('expected finite CPU FP32 checkpoint')
        rows.append((name, str(x.dtype), list(x.shape), digest(x.detach().contiguous().numpy().tobytes())))
    return digest(json.dumps(rows).encode())


def _inventory(checkpoints):
    fits = {f'{s}-{l}-{a}' for s,l,a in product(SEEDS, LANGS, ARMS)}
    if set(checkpoints) != fits or any(set(c) != set(SNAPSHOTS) for c in checkpoints.values()):
        raise ValueError('incomplete locked checkpoint matrix')
    return {fit: {snap: _state_hash(states[snap]) for snap in SNAPSHOTS}
            for fit, states in checkpoints.items()}


def _indices(panel, lang, name):
    keys = panel['keys']
    lookup = {tuple(k): j for j,k in enumerate(keys)}
    expected = list(product(TASKS[lang], range(64), *GRIDS[name]))
    if len(keys) != len(expected) or set(lookup) != set(expected):
        raise ValueError('missing or duplicate panel keys')
    if any(len(x) != 2*len(keys) for x in panel['data'].values()):
        raise ValueError('panel member count')
    if name == 'main':
        coverage = panel['coverage']
        if len(coverage) != len(keys) or not all(type(x) is bool for x in coverage):
            raise ValueError('invalid word coverage')
    # Within each cell, family first, then matched index (held triple = i // 4).
    return {f'{name}-{p}-{k}': np.array([[lookup[t,i,p,k] for i in range(64)]
                                          for t in TASKS[lang]])
            for p,k in product(*GRIDS[name])}


def _unique(x):
    """Exact byte rows, retaining order within each row and a scatter map."""
    a = x.contiguous().numpy().reshape(len(x), -1)
    rows = a.view(np.dtype((np.void, a.strides[0]))).ravel()
    _, keep, inverse = np.unique(rows, return_index=True, return_inverse=True)
    return x[keep], inverse.reshape(-1)


def _encode(reader, tokens, query):
    rows, ix = _unique(tokens)
    # Group by last non-pad position; never clip content, even with interior pads.
    lengths = (rows.ne(0) * torch.arange(1, rows.size(1)+1)).amax(1)
    order = lengths.argsort(stable=True)
    fields = []
    for ids in order.split(32):
        batch = rows[ids, :int(lengths[ids[-1]])]
        logits = predict(reader, batch.long(), query)
        fields.append(canonical_ids(argmax(logits.softmax(-1)), logits.size(-1)))
    return torch.cat(fields)[order.argsort()[ix]]


def _routes(system, p, q, gp, gq, codes):
    # Collapse repeated inputs to the frozen core, not unordered-equivalent
    # graphs. No gold input participates in the first (predicted) route.
    names = ('core', 'gold_facts', 'gold_query', 'gold_core')
    events = torch.cat([torch.cat(pair, dim=1) for pair in ((p,q), (gp,q), (p,gq), (gp,gq))])
    rows, ix = _unique(events)
    answers = []
    codec = system.codec
    for batch in rows.split(128):
        logits = system.parts['core'](codec.events(batch))
        answers.append(codec.unpack_answers(codec.answers(argmax(logits))))
    answers = torch.cat(answers)[ix].view(4, len(codes), 5)
    # Invalid answers unpack to all zeros, never a valid one-unit target.
    return dict(zip(names, answers.eq(codes).all(-1))), answers[0]


def _decode(system, tokenizer, predicted, gold, members):
    rows, ix = _unique(predicted)
    texts = {}
    for dst in LANGS:
        decoded = []
        for batch in rows.split(64):
            wire = system.codec.answers(batch)
            tokens = system.parts['dec_'+dst].decode(wire, BOS, EOS)
            tokens = tokens.masked_fill(~wire.valid.any(1, keepdim=True), 0)
            decoded.extend(decode_text(tokenizer, row) for row in tokens.tolist())
        texts[dst] = pred = [decoded[i] for i in ix]
        target = gold if dst == 'en' else [_ES.get(w,w) for w in gold]
        members[dst] = torch.tensor([a == b for a,b in zip(pred, target, strict=True)])
        members[dst+'_valid'] = torch.tensor([x is not None for x in pred])
    members['both'] = members['en'] & members['es']
    return texts


@torch.inference_mode()
def measure(reader, system, panel, tokenizer):
    data = panel['data']
    codes = data['codes'].long()
    if not codes[:,1:].eq(torch.tensor([1,0,0,0])).all() or (codes[:,0] < 2).any():
        raise ValueError('expected one-unit answers')
    gold = [system.labels[c] for c in codes[:,0].tolist()]
    p = _encode(reader, data['p_tokens'], False)
    q = _encode(reader, data['q_tokens'], True)
    gp, gq = data['p_fields'].long(), data['q_fields'].long()
    members, predicted = _routes(system, p, q, gp, gq, codes)
    members['passage'] = _facts(p).eq(_facts(gp)).all(1)
    members['query'] = q.eq(gq).flatten(1).all(1)
    members['joint'] = members['passage'] & members['query']
    texts = _decode(system, tokenizer, predicted, gold, members)
    pairs = {k:v.view(-1,2).all(1).tolist() for k,v in members.items()}
    for dst, pred in texts.items():
        pairs[dst+'_changed'] = [a is not None and b is not None and a != b
                                 for a,b in zip(pred[::2], pred[1::2])]
    return dict(keys=panel['keys'], members={k:v.tolist() for k,v in members.items()},
                pairs=pairs, texts=texts, gold=gold, core_codes=predicted.tolist())


def _tables(record, indices):
    tables = {}
    for name, row in record.items():
        metrics = {k:np.asarray(v) for k,v in row['pairs'].items()}
        for k,v in row['members'].items():
            members = np.asarray(v).reshape(-1,2)
            metrics['single_'+k] = members.mean(1, dtype=np.float32)
            if name == 'main':
                metrics['second_'+k] = members[:,1]
        if name == 'main':
            metrics['covered'] = np.asarray(row['coverage'])
        for label, ix in indices[name].items():
            tables[label] = {k:v[ix] for k,v in metrics.items()}
    return tables


def _rates(x):
    return dict(mean=float(x.mean()), starts=dict(zip(STARTS, x.mean((1,2,3)).tolist())),
                languages=dict(zip(LANGS, x.mean((0,2,3)).tolist())),
                families=dict(zip(FAMILIES, x.mean((0,1,3)).tolist())))


def _subset(block, mask):
    n = int(mask.sum())
    return dict(pair_observations=n, mean={k:float(v[mask].mean()) if n else None
                                         for k,v in block.items() if k != 'covered'})


def _summary(tables, aliases):
    cells = {a:{} for a in ARMS}
    primary = {'UH': [], 'FS': []}
    for arm, snap in product(ARMS, SNAPSHOTS):
        rows = [tables[f'{s}-{l}-{arm}', aliases[f'{s}-{l}-{arm}'][snap]]
                for s,l in product(SEEDS, LANGS)]
        cell = cells[arm][snap] = {}
        for label, metrics in rows[0].items():
            block = {k:np.stack([r[label][k] for r in rows]).reshape(3,2,5,64) for k in metrics}
            cell[label] = {k:_rates(x) for k,x in block.items() if not k.startswith('second_')}
            name, panel, kind = label.split('-')
            if name != 'main':
                continue
            if snap == 'selected' and kind == 'bag' and panel in primary:
                primary[panel].append(block['passage'])
            if panel.startswith('U'):
                for suffix, mask in [('known', block['covered']), ('uncovered', ~block['covered'])]:
                    cell[label+'-'+suffix] = _subset(block, mask)
            if kind == 'broad':
                # Location's second member changes polarity/status (18Y i % 3).
                for j, status in enumerate(('negative_only', 'conflicting_signs', 'two_positive')):
                    mask = np.zeros_like(block['passage'])
                    mask[:,:,0,j::3] = True
                    cell[label+'-'+status] = _subset(block, mask)
    return dict(primary=analyze(np.stack(primary['UH']), np.stack(primary['FS'])), cells=cells)


def read_locked(folder: Path, dest: Path, pack, original, checkpoints, partner_hashes):
    """Call once after external release, terminal and selection receipt checks."""
    aliases = _inventory(checkpoints)
    tok = Tokenizer.from_str(pack['tokenizer'])
    systems = {}
    for seed in SEEDS:
        system = System('categorical', seed, pack['manifest'], pack['vectors']).eval()
        system.load_state_dict(original[seed])
        if pins(system) != partner_hashes[str(seed)]:
            raise ValueError('partner mismatch')
        systems[seed] = system
    inputs = {}
    for lang in LANGS:
        panels = {name:torch.load(folder/f'{lang}-locked{suffix}.pt', map_location='cpu', weights_only=True)
                  for name,suffix in [('main',''), ('diag','-diag')]}
        indices = {name:_indices(panel, lang, name) for name,panel in panels.items()}
        inputs[lang] = panels, indices
    dest.mkdir(exist_ok=False)
    hashes, tables = {}, {}
    for lang, (panels, indices) in inputs.items():
        for seed, arm in product(SEEDS, ARMS):
            fit = f'{seed}-{lang}-{arm}'
            system = systems[seed]
            reader = Reader(*SHAPES[arm], seed + (100 if lang == 'es' else 0)).eval()
            for snap, sha in aliases[fit].items():
                if (fit, sha) in tables:
                    continue
                reader.load_state_dict(checkpoints[fit][snap])
                record = {name:measure(reader, system, panel, tok) for name,panel in panels.items()}
                for name, panel in panels.items():
                    if 'coverage' in panel:
                        record[name]['coverage'] = panel['coverage']
                tables[fit,sha] = _tables(record, indices)
                path = dest/f'{fit}-{sha}.json.gz'
                raw = json.dumps(record, allow_nan=False, separators=(',', ':')).encode()
                compressed = gzip.compress(raw, compresslevel=1, mtime=0)
                with path.open('xb') as out:
                    out.write(compressed)
                hashes[path.name] = digest(compressed)
            if pins(system) != partner_hashes[str(seed)]:
                raise ValueError('partner mutated')
            print('Completed locked', fit, flush=True)
    result = dict(_summary(tables, aliases), aliases=aliases, hashes=hashes,
                  scope='Synthetic only; no human validation. Rates are fractions.')
    with (dest/'summary.json').open('x') as out:
        json.dump(result, out, allow_nan=False, indent=2)
    return result
