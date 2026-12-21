"""Build paired encoder-only streams from the pinned grounded-v2 training batches."""
import argparse
from collections import Counter
import json
from pathlib import Path

import tokenizers
import torch

from .ms5b2_data import exclusions, panels, train_pairs
from .run_ms5a import MANIFEST, checked
from .run_s18b import load
from .s18b_prepare import LANGS, digest, encode_rows

ARMS = ('B', 'C')
KEYS = ('fields', 'passage_en', 'passage_es', 'question_en', 'question_es')


def build(folder, dest):
    checked(folder/'manifest.json', MANIFEST)
    pack = load(folder)
    tok = tokenizers.Tokenizer.from_str(pack['tokenizer'])
    labels = pack['labels']
    primary = panels()
    exclude = exclusions(primary)
    panel_hash = digest(json.dumps(primary, sort_keys=True).encode())
    for rows in primary.values():
        encode_rows(rows, labels, tok)
    orig = pack['train']
    indices = torch.tensor([labels.index(p) for p in ('older', 'younger', 'heavier', 'lighter')])
    mask = torch.isin(orig['fields'][:, :, -1, 0], indices)
    if mask.shape != (5000, 16) or not mask.sum(1).eq(2).all():
        raise ValueError('unexpected comparison allocation')
    candidates = [pair for step in range(len(mask)) for pair in train_pairs(step, exclude)]
    if len(candidates) != int(mask.sum()):
        raise ValueError('incomplete replacement stream')
    stats = Counter(len(b['facts']) for b, _ in candidates)
    streams, hashes = {}, {}
    for arm, rows in zip(ARMS, zip(*candidates, strict=True), strict=True):
        if any(r['group'] in exclude for r in rows):
            raise ValueError('overlap with reserved groups')
        encoded = encode_rows(rows, labels, tok)
        streams[arm] = {}
        for k in KEYS:
            target = orig[k].clone()
            source = encoded[k].short()
            if k != 'fields':
                if source.shape[-1] > target.shape[-1]:
                    raise ValueError('replacement exceeds original padded width')
                source = torch.nn.functional.pad(source, (0, target.shape[-1]-source.shape[-1]))
            target[mask] = source
            streams[arm][k] = target
            hashes[arm+'-'+k] = digest(target.numpy().tobytes())
    b, c = (streams[k] for k in ARMS)
    for l in LANGS:
        if not torch.equal(b['question_'+l], c['question_'+l]):
            raise ValueError('unmatched query')
        x, y = (t['passage_'+l][mask] for t in (b, c))
        if not torch.equal(x.sort(-1).values, y.sort(-1).values):
            raise ValueError('unmatched token bags')
    if not torch.equal(b['fields'][:, :, :, 0], c['fields'][:, :, :, 0]):
        raise ValueError('predicate mismatch')
    changed = int((b['fields'] != c['fields']).flatten(2).any(-1).sum())
    if not changed:
        raise ValueError('empty treatment')
    info = dict(manifest=MANIFEST, panels=panel_hash, counts=dict(stats), changed=changed, hashes=hashes)
    dest.mkdir(exist_ok=False, parents=True)
    torch.save(dict(info=info, streams=streams), dest/'train.pt')
    (dest/'stream.json').write_text(json.dumps(info, indent=2)+'\n')
    print(json.dumps(info))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(args.folder, args.dest)
