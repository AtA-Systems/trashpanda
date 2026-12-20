"""Compile the fixed 16C teacher-forcing stream. No fitted models or test scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.tasks import ANSWERS
from s16b_prepare import digest
import s16c_text as text
from s16c_train import LANGS, WIDTHS, counted_flops, make_decoder

STEPS = 1000


def compile_stream():
    rows = [text.batch(i) for i in range(STEPS)]
    train = {'ids': torch.tensor([[ANSWERS.index(symbol) for _, symbol in batch] for batch in rows])}
    dummy = Slots(torch.zeros(16, 32, 256), torch.ones(16, 32, dtype=torch.bool))
    flops = {}
    for lang in LANGS:
        t = train[lang] = torch.stack([text.tokens(lang, batch) for batch in rows])
        if t.shape != (STEPS, 16, 9) or t.eq(text.tokenizer(lang).UNK).any():
            raise ValueError('wrong target layout')
        flops[lang] = {w: counted_flops(make_decoder(w, lang, 0, 'cpu'), dummy, t[0]) for w in WIDTHS}
    val, test, _ = text.panels()
    manifest = dict(seed=text.SEED, steps=STEPS, flops=flops, splits=digest([val, test]),
                    tokenizers={l: text.tokenizer(l).identity for l in LANGS},
                    renderer=sha256(Path(text.__file__).read_bytes()).hexdigest(),
                    stream={k: sha256(v.numpy().tobytes()).hexdigest() for k, v in train.items()})
    return dict(manifest=manifest, train=train)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    dest = parser.parse_args().output
    torch.set_num_threads(1)
    payload = compile_stream()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as out:
        torch.save(payload, out)
    print(json.dumps(payload['manifest'], sort_keys=True))
