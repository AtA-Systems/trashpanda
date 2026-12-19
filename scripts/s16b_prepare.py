"""Compile the common 16B stream on CPU. No model fitting or held-out scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.training import pad_fields
from trashpanda.cognition.language import Tokenizer
import s16b_data as data
from s16b_train import LANGS, WIDTHS, counted_flops, make_encoder
from s16b_text import parse, render, vocab

STEPS = 5000
CONDITIONS = ('C', 'N', 'P')


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def fields(rows):
    return pad_fields([tasks.structured_rows(task, 32) for task, _ in rows], 32).short()


def encode(rows, lang, tokenizer, signatures, lengths):
    texts = []
    for task, family in rows:
        text = render(task, lang, family)
        if parse(text, lang) != task:
            raise ValueError(f'{lang} {family} semantic mismatch')
        texts.append(text)
        signatures.add(re.sub(r'\b([elv])\d+\b', r'\1#', text))
        lengths[len(text.split()) + 2] += 1
    tokens = tokenizer.batch(texts)
    if tokens.eq(Tokenizer.UNK).any():
        raise ValueError(f'unknown {lang} token')
    return tokens.short()


def costs(tokens, tokenizer):
    # All training batches within a language have the same actual padded length.
    target = Slots(torch.zeros(32, 32, 256), torch.ones(32, 32, dtype=torch.bool))
    return {w: counted_flops(make_encoder(w, tokenizer, 0, 'cpu'), tokens[0].long(), target)
            for w in WIDTHS}


def compile_stream():
    val, test, blocked = data.panels()
    tokenizers = {lang: Tokenizer(vocab(lang)) for lang in LANGS}
    shapes = {lang: set() for lang in LANGS}
    lengths = {lang: {'training': Counter()} for lang in LANGS}
    facts = set()
    x = {lang: [] for lang in LANGS}
    y = []
    for step in range(STEPS):
        rows = data.batch(step, blocked)
        facts.update(data.facts((task,)) for task, _ in rows[::2])
        y.append(fields(rows))
        for lang, tokenizer in tokenizers.items():
            x[lang].append(encode(rows, lang, tokenizer, shapes[lang], lengths[lang]['training']))
    train = {'fields': torch.stack(y)}
    validation, flops = {}, {}
    for lang, tokenizer in tokenizers.items():
        n = max(lengths[lang]['training'])
        train[lang] = torch.stack([torch.nn.functional.pad(t, (0, n-t.size(1))) for t in x[lang]])
        seen = set(train[lang].unique().tolist()) | {Tokenizer.PAD}
        flops[lang] = costs(train[lang], tokenizer)
        validation[lang] = {}
        for split, groups in [('val', val), ('test', test)]:
            for cond in (*CONDITIONS, 'control'):
                rows = data.panel_rows(groups, split, cond)
                signatures = set()
                counts = lengths[lang][split + '-' + cond] = Counter()
                tokens = encode(rows, lang, tokenizer, signatures, counts)
                if not set(tokens.unique().tolist()) <= seen:
                    raise ValueError(f'untrained token {lang}/{split}/{cond}')
                if cond == 'P':
                    if signatures & shapes[lang]:
                        raise ValueError(f'reused construction {lang}/{split}')
                    shapes[lang].update(signatures)
                if split == 'val' and cond in CONDITIONS:
                    validation[lang][cond] = (tokens, fields(rows))
    manifest = dict(seed=data.SEED, steps=STEPS, distinct_facts=len(facts), flops=flops,
                    lengths=json.loads(json.dumps(lengths)),
                    splits=digest([val, test]), renderer=sha256(Path(__file__).with_name('s16b_text.py').read_bytes()).hexdigest(),
                    tokenizers={l: t.identity for l, t in tokenizers.items()},
                    stream={k: sha256(t.numpy().tobytes()).hexdigest() for k, t in train.items()})
    return dict(manifest=manifest, train=train, validation=validation)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    torch.set_num_threads(1)
    prepared = compile_stream()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        torch.save(prepared, f)
    print(json.dumps(prepared['manifest'], sort_keys=True))
