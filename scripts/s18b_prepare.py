"""Train-only schema, tokenizer and tensor stream. Never fit on 18A material."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import torch

from . import s18b_data as data
from .s18b_ground import grounded
from .s18_synthesis import tokens
from .s18b_noise import fold
from .s18b_schema import BOUND, END, SEEDS, VERSION, Codec, check_capacity, records, training_codebook

LANGS = ('en', 'es')
BOS, EOS = 1, 2
SPECIAL = ['<pad>', '<bos>', '<eos>']
BANK_PIN = '7d99c9da4cd8b6a01bf36119789256f2a862bee3bf61ece90f545f6a03d74bfc'


def digest(raw):
    return sha256(raw).hexdigest()


def source(text):
    # Separate punctuation before BPE. Every word, including the first, has
    # the same prefix so a change in position cannot change the token bag.
    return ' '.join(tokens(text))


def fit_text(corpus):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=768, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  min_frequency=2, show_progress=False)
    tokenizer.train_from_iterator(corpus, trainer)
    return tokenizer


def encode_text(tokenizer, text, *, output=False):
    raw = unicodedata.normalize('NFC', text) if output else source(text)
    ids = tokenizer.encode(raw).ids
    if not ids or min(ids) < len(SPECIAL) or len(ids) + 2 > (33 if output else 160):
        raise ValueError('invalid, reserved or over-capacity text')
    if tokenizer.decode(ids).strip() != raw:
        raise ValueError('text codec is not reversible')
    return [BOS, *ids, EOS]


def decode_text(tokenizer, ids):
    """Reject empty, invalid and unterminated generations rather than repairing them."""
    ids = list(ids)
    if EOS not in ids:
        return None
    n = ids.index(EOS)
    if not n or any(ids[n+1:]) or min(ids[:n]) < len(SPECIAL):
        return None
    text = tokenizer.decode(ids[:n]).strip()
    return text if text and '\ufffd' not in text else None


def inventory(rows):
    symbols, corpus = set(), []
    for row in rows:
        for event in (*row['facts'], row['query']):
            symbols.update(event)
        symbols.update(row['answer'])
        for lang in LANGS:
            corpus.extend((source(row['passage'][lang]), source(row['question'][lang]), row['text'][lang]))
    labels = ['', '<end>', *sorted(symbols - {''})]
    if len(labels) > BOUND or len(set(labels)) != len(labels):
        raise ValueError(f'invalid concept inventory: {len(labels)}')
    return labels, fit_text(corpus)


def encode_rows(rows, labels, tokenizer):
    index = {name:i for i,name in enumerate(labels)}
    arrays = {'fields': [], 'codes': []}
    for row in rows:
        grid = records(row['facts'], row['query'])
        answer = row['answer']
        if (not 1 <= len(answer) <= 4 or any(index[w] < 2 for w in answer)
                or answer != data.resolve(row['facts'], row['query'])):
            raise ValueError('unsupported answer or oracle disagreement')
        arrays['fields'].append([[index[s] for s in event] for event in grid])
        arrays['codes'].append([*[index[s] for s in answer], END, *([0] * (4-len(answer)))])
    result = {key:torch.tensor(values, dtype=torch.long) for key, values in arrays.items()}
    for name in ('passage', 'question', 'text'):
        for lang in LANGS:
            xs = [encode_text(tokenizer, row[name][lang], output=name == 'text') for row in rows]
            length = max(map(len, xs))
            result[name+'_'+lang] = torch.tensor([x + [0]*(length-len(x)) for x in xs], dtype=torch.long)
    return result


def verify_bank(folder, tokenizer, training_hashes):
    """Read-only build audit, no fitting, model inference or score calculation."""
    raw = (folder/'manifest.json').read_bytes()
    if digest(raw) != BANK_PIN:
        raise ValueError('unexpected 18A manifest')
    checked = Counter()
    for filename, meta in json.loads(raw)['files'].items():
        blob = (folder/filename).read_bytes()
        if digest(blob) != meta['sha256']:
            raise ValueError('18A hash failure')
        for line in blob.splitlines():
            pair = json.loads(line)
            bags = []
            for item in pair['items']:
                if prompt_id(item['passage'], item['question']) in training_hashes:
                    raise ValueError('overlap with 18A')
                try:
                    ids = encode_text(tokenizer, item['passage'])
                    encode_text(tokenizer, item['question'])
                except ValueError:
                    checked['unencodable'] += 1
                    continue
                bags.append(Counter(ids))
                checked['inputs'] += 1
            if pair['kind'] == 'bag' and len(bags) == 2:
                if bags[0] != bags[1]:
                    raise ValueError('BPE introduced a shortcut')
                checked['bag_pairs'] += 1
    if checked['unencodable']:
        raise ValueError(f'18A capacity failure: {checked}')
    return dict(checked)


def prompt_id(passage, question):
    return digest((source(passage) + '\n' + source(question)).encode())


def prepare(steps=256, bank=None):
    if not 1 <= steps <= 5000:
        raise ValueError('stream length must be 1..5000 batches')
    rows = [row for step in range(min(steps, 256)) for row in grounded(step)]
    labels, tokenizer = inventory(rows)
    batches, groups, canonical, seen, counts = [], [], {}, {}, Counter()
    for step in range(steps):
        batch = grounded(step)
        if len(batch) != 16:
            raise ValueError('wrong training batch size')
        for row in batch:
            key = row['answer']
            if canonical.setdefault(key, row['text']) != row['text']:
                raise ValueError(f'noncanonical decoding of {key}')
            for lang in LANGS:
                text = prompt_id(row['passage'][lang], row['question'][lang])
                if seen.setdefault(text, key) != key:
                    raise ValueError('identical text with contradictory supervision')
            counts[row['family']] += 1
            groups.append(row['group'])
        batches.append(encode_rows(batch, labels, tokenizer))
    train = {}
    for name in batches[0]:
        width = max(t[name].size(-1) for t in batches)
        train[name] = torch.stack([torch.nn.functional.pad(b[name], (0, width-b[name].size(-1)))
                                   for b in batches]).short()
    fields, codes = train['fields'].flatten(0, 1).long(), train['codes'].flatten(0, 1).long()
    prefix = min(steps, 256) * 16
    vectors = training_codebook(fields[:prefix], codes[:prefix], len(labels))
    for table in (None, vectors):
        codec = Codec(len(labels), table)
        check_capacity(codec)
        for x, y in zip(fields.split(128), codes.split(128), strict=True):
            if (not torch.equal(codec.unpack_events(codec.events(x)), x)
                    or not torch.equal(codec.unpack_answers(codec.answers(y)), y)):
                raise ValueError('training payload round trip failed')
    manifest = dict(schema=VERSION, stream='grounded-v2', steps=steps, batch=16, families=dict(counts),
                    seeds=list(SEEDS), inventory_rows=prefix, labels=labels,
                    folds=dict(Counter(str(fold(group)) for group in groups)),
                    groups_digest=digest(json.dumps(groups).encode()),
                    bank_pin=BANK_PIN if bank else None,
                    groups=len(set(groups)), distinct_inputs=len(seen), concepts=len(labels),
                    vocab=tokenizer.get_vocab_size(), tokenizer=digest(tokenizer.to_str().encode()),
                    tensors={name:digest(t.numpy().tobytes()) for name,t in train.items()},
                    shapes={k:list(v.shape) for k,v in train.items()},
                    codebook=digest(vectors.numpy().tobytes()),
                    bank=verify_bank(bank, tokenizer, seen) if bank else None)
    return dict(manifest=manifest, train=train, groups=groups, labels=labels,
                tokenizer=tokenizer.to_str(), vectors=vectors)


def training_batch(pack, step, device='cpu'):
    """Upcast only one shared exposure batch. Reject negative/wrapped steps."""
    if type(step) is not int or not 0 <= step < pack['manifest']['steps']:
        raise IndexError('outside the prepared stream')
    return {key:values[step].to(device=device, dtype=torch.long) for key,values in pack['train'].items()}


def check_independence(train):
    """A given input to a module must have one target, regardless of partner."""
    counts = {}
    for lang in LANGS:
        for source_name, target in [('passage', train['fields'][:, :, :7]),
                                    ('question', train['fields'][:, :, 7]),
                                    ('codes', train['text_'+lang])]:
            name = source_name if source_name == 'codes' else source_name+'_'+lang
            seen = {}
            for x, y in zip(train[name].flatten(0, 1).numpy(), target.flatten(0, 1).numpy(), strict=True):
                label = y.tobytes()
                if seen.setdefault(x.tobytes(), label) != label:
                    raise ValueError(f'inconsistent independent supervision: {name}')
            counts[source_name+'_'+lang] = len(seen)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--bank', type=Path, default=Path('prepared/s18-bank'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    pack = prepare(args.steps, args.bank)
    args.destination.mkdir(parents=True, exist_ok=False)
    torch.save(pack, args.destination/'stream.pt')
    (args.destination/'manifest.json').write_text(json.dumps(pack['manifest'], indent=2, sort_keys=True)+'\n')
    print('Verified stream:', args.steps, 'steps;', len(pack['labels']), 'concept IDs')


if __name__ == '__main__':
    main()
