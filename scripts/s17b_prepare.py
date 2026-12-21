"""Prepare the train-only oracle index stream. No private inputs or model fitting."""
import sys
from pathlib import Path

import torch
import s17b_data as data
from s17b_train import tokens, counted_flops, make_decoder
from s16b_prepare import digest
from run_s16 import sha


def examples():
    return [('literal', name) for name in data.splits()['train']] + list(data.KNOWN)


def prepare():
    records = examples()
    index = {row: i for i, row in enumerate(records)}
    ids = torch.tensor([[index[x] for x in data.batch(step)] for step in range(data.STEPS)])
    probe = data.batch(0)
    flops = counted_flops(make_decoder(0, 'cpu'), data.slots(probe, 'typed'), tokens(probe, 'en'))
    manifest = dict(schema=sha(data.__file__), steps=data.STEPS, seed=data.SEED,
                    splits=digest(data.splits()), stream=digest(ids.tolist()), cutoffs={},
                    alphabet=data.ALPHABET, flops_per_update=flops)
    return dict(manifest=manifest, ids=ids)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    pack = prepare()
    with dest.open('xb') as f:
        torch.save(pack, f)
    print(pack['manifest'])
