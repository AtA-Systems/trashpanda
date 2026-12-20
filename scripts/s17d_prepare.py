"""Build only training and validation tensors for the independent 17D reader."""
from pathlib import Path
import sys
import torch
import s17d_data as data
import s17d_text as text
import s17d_model as model
from s16b_prepare import digest
from run_s16 import sha


def encode(rows):
    codes = [data.answer(r) for r in rows]
    labels = model.fields(rows)
    if model.rule(model.input_wire(labels)).tolist() != codes:
        raise ValueError('oracle mismatch')
    return dict(fields=labels, codes=torch.tensor(codes),
                **{f'enc_{l}':text.input_tokens(rows,l) for l in data.LANGS},
                **{f'dec_{l}':text.answer_tokens(codes,l) for l in data.LANGS})


def prepare():
    probe = encode(data.batch(0))
    flops = {m:model.counted_flops(m,probe) for m in model.MODULES}
    train = {k:torch.empty((data.STEPS,*x.shape),dtype=torch.int16) for k,x in probe.items()}
    for step in range(data.STEPS):
        for key,x in encode(data.batch(step)).items():
            train[key][step] = x
    groups = data.panels()
    validation = {c:encode([r for w in worlds for r in w]) for c,worlds in groups['val'].items()}
    manifest = dict(steps=data.STEPS, seed=data.SEED, splits=digest(groups), cutoffs={},
                    schema=sha(data.__file__), renderer=sha(text.__file__), flops=flops,
                    source={l:text.source_tokenizer(l).identity for l in data.LANGS},
                    target={l:text.output_tokenizer(l).identity for l in data.LANGS})
    return dict(manifest=manifest, train=train, validation=validation)


if __name__=='__main__':
    path = Path(sys.argv[1])
    path.mkdir(parents=True,exist_ok=True)
    pack = prepare()
    for file,obj in [('stream.pt',pack),('empty.pt',{})]:
        with (path/file).open('xb') as f:
            torch.save(obj,f)
    print('Prepared',pack['manifest']['steps'],'steps')
