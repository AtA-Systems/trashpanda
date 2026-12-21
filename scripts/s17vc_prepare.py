"""Preparation and exposure audit for grounded vocabulary breadth (synthetic)."""
from collections import Counter
from pathlib import Path
import sys
import unicodedata

import torch
from torch.nn.functional import pad
from trashpanda.cognition.language import Tokenizer
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.tasks import execute
from run_s16 import sha
from s16b_train import counted_flops, make_encoder
from s16b_prepare import digest, fields
import s17vc_data as data
import s17vc_text as text

LENGTH = 64


def encode(rows, lang, tokenizer, frequencies=None):
    sentences = [text.render(f, q, lang, frame) for f,q,frame in rows]
    if frequencies is not None:
        frequencies.update(unicodedata.normalize('NFC', word.casefold())
                           for line in sentences for word in line.split() if word.isalpha())
    ids = tokenizer.batch(sentences)
    if ids.eq(Tokenizer.UNK).any() or ids.size(1) > LENGTH or ids.max().item() > 255:
        raise ValueError('unknown or unrepresentable token sequence')
    return pad(ids, (0, LENGTH-ids.size(1))).byte()


def targets(rows):
    return fields([(data.task(row), None) for row in rows])


def prepare():
    tokenizers = {l: Tokenizer(text.vocab(l)) for l in data.LANGS}
    train = {arm:{l:torch.empty(data.STEPS,32,LENGTH,dtype=torch.uint8) for l in data.LANGS}
             for arm in data.ARMS}
    counts = {arm:{l:Counter() for l in data.LANGS} for arm in data.ARMS}
    train['fields'] = torch.empty(data.STEPS,32,32,6,dtype=torch.int16)
    for i in range(data.STEPS):
        for arm in data.ARMS:
            rows = data.batch(i, arm)
            y = targets(rows)
            if arm == 'base':
                train['fields'][i] = y
            elif not torch.equal(y, train['fields'][i]):
                raise ValueError('arm target mismatch')
            for l in data.LANGS:
                train[arm][l][i] = encode(rows,l,tokenizers[l],counts[arm][l])
    panels = data.panels()
    validation = {}
    for split, groups in panels.items():
        for c, worlds in groups.items():
            rows = [row for w in worlds for row in w]
            tokens = {l:encode(rows,l,tok) for l,tok in tokenizers.items()}
            if split == 'val':
                validation[c] = dict(tokens=tokens, fields=targets(rows),
                                     gold=[execute(data.task(r))[0] for r in rows])
    dummy = Slots(torch.zeros(32,32,256), torch.ones(32,32,dtype=torch.bool))
    costs = {l:counted_flops(make_encoder(128,tok,0,'cpu'),train['base'][l][0].long(),dummy)
             for l,tok in tokenizers.items()}
    manifest = dict(steps=data.STEPS, seed=data.SEED, cutoffs={}, splits=digest(panels),
                    renderer=sha(text.__file__), generator=sha(data.__file__),
                    tokenizers={l:t.identity for l,t in tokenizers.items()}, flops=costs,
                    forms={a:{l:dict(freq) for l,freq in d.items()} for a,d in counts.items()})
    return dict(manifest=manifest, train=train, validation=validation)


if __name__ == '__main__':
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    pack = prepare()
    with path.open('xb') as f:
        torch.save(pack, f)
    m = pack['manifest']
    print('verified', m['splits'], m['flops'], {a:{l:len(f) for l,f in d.items()} for a,d in m['forms'].items()})
