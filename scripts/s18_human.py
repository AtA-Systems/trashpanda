"""Bounded, checksum-pinned external QA diagnostics. No dataset scripts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

RUN = Path('runs/s18-human')
BANK = Path('prepared/s18-human')
SEED = 'ms4-18-human-v1'
USE = 'external diagnostic only; no training, tuning or independent certification'
SOURCES = {
    'es': {
        'repo': 'PlanTL-GOB-ES/SQAC',
        'revision': 'f9928e8819596a601b8887cc5f8598b15d589a82',
        'split': 'dev',
        'file': 'dev.json',
        'license': 'Card metadata CC BY-SA 4.0; prose CC BY 4.0; unresolved. See source terms.',
        'passage_terms': {'wikipedia': 'CC BY-SA 3.0', 'wikinews': 'CC BY 2.5', 'ancora': 'CC BY 4.0'},
        'credit': 'SEDIA (2022); BSC TeMU; source contributors',
        'origin': 'Commissioned native-speaker questions on Spanish sources; passage authorship and translation history unverified per item.',
    },
    'en': {
        'repo': 'rajpurkar/squad',
        'revision': '7b6d24c440a36b6815f21b70d25016731768db1f',
        'split': 'validation',
        'file': 'plain_text/validation-00000-of-00001.parquet',
        'license': 'CC BY-SA 4.0 per dataset card; retain Wikipedia attribution',
        'credit': 'Rajpurkar et al. (2016); Wikipedia contributors',
        'origin': 'Original SQuAD v1.1 crowdworker questions on English Wikipedia; native status and prior translations unverified.',
    },
}
PINS = {
    'es-README.md': '0577be1f6bea541e2a947e312345f082d5400ee773145e8d70f341bb5bbef549',
    'es-dev.json': 'ec748f222626e5081a34193ca469bcf8112092837678a6948a2d6ae7d6629d1a',
    'en-README.md': 'fb89c5d06573a2c7b7fb671ad60f5c1f3be2ccd7a63162f41b9e613abca0f0b8',
    'en-validation-00000-of-00001.parquet': '8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7',
    'dev-v1.1.json': '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9',
}
ORIGINAL = 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(name, url, fetch, inventory):
    path = RUN / 'raw' / name
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    elif fetch:
        with urlopen(url, timeout=30) as response:
            data = response.read(8_000_001)
    else:
        raise FileNotFoundError(f'{path} missing; use --fetch')
    if len(data) > 8_000_000 or sha(data) != PINS[name]:
        raise ValueError(f'oversize or checksum mismatch: {name}')
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    inventory[name] = dict(url=url, sha256=sha(data), bytes=len(data))
    return data


def nested(data):
    for article in json.loads(data)['data']:
        for para in article['paragraphs']:
            for q in para['qas']:
                yield dict(id=q['id'], title=article['title'], source=article.get('source', 'wikipedia'),
                           context=para['context'], question=q['question'], answers=q['answers'])


def english(data):
    import pyarrow.parquet as pq
    from pyarrow import BufferReader

    for row in pq.read_table(BufferReader(data), use_threads=False).to_pylist():
        a = row.pop('answers')
        answers = [dict(text=t, answer_start=s) for t, s in zip(a['text'], a['answer_start'], strict=True)]
        yield dict(row, source='wikipedia', answers=answers)


def valid(row):
    context = row['context']
    if not context.strip() or not row['question'].strip() or not row['answers']:
        return False
    for answer in row['answers']:
        start, text = answer['answer_start'], answer['text']
        if type(start) is not int or start < 0 or not text.strip() or context[start:start + len(text)] != text:
            return False
    return True


def sample(rows, lang):
    seen = set()
    eligible = []
    for row in rows:
        key = row['id']
        if not key.strip() or key in seen:
            raise ValueError('empty or repeated question id')
        seen.add(key)
        if valid(row):
            eligible.append(dict(row, language=lang, use=USE))
    eligible.sort(key=lambda r: (sha(f"{SEED}:{lang}:{r['id']}".encode()), r['id']))
    chosen = eligible[:100]
    if not chosen:
        raise ValueError('no usable questions')
    stats = dict(total=len(seen), rejected=len(seen) - len(eligible), eligible=len(eligible),
                 selected=len(chosen), contexts=len({r['context'] for r in chosen}),
                 spans=sum(len(r['answers']) for r in chosen), sources=Counter(r['source'] for r in chosen))
    return chosen, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='download missing pinned files only')
    fetch = parser.parse_args().fetch
    inventory, outputs, banks = {}, {}, {}
    for lang, spec in SOURCES.items():
        root = f"https://huggingface.co/datasets/{spec['repo']}"
        rev, file = spec['revision'], spec['file']
        load(f'{lang}-README.md', f'{root}/raw/{rev}/README.md', fetch, inventory)
        raw = load(f'{lang}-{Path(file).name}', f'{root}/resolve/{rev}/{file}', fetch, inventory)
        if lang == 'en':
            rows = list(english(raw))
            reference = load('dev-v1.1.json', ORIGINAL, fetch, inventory)
            if rows != list(nested(reference)):
                raise ValueError('HF validation differs from original SQuAD v1.1')
        else:
            rows = list(nested(raw))
        chosen, stats = sample(rows, lang)
        data = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in chosen).encode()
        path = BANK / f'{lang}.jsonl'
        banks[path] = data
        outputs[lang] = dict(stats, path=str(path), sha256=sha(data))
    manifest = dict(use=USE, seed=SEED, sources=SOURCES, inputs=inventory, outputs=outputs,
                    english_original_exact_rows=outputs['en']['total'], input_bytes=sum(i['bytes'] for i in inventory.values()))
    BANK.mkdir(parents=True, exist_ok=True)
    for path, data in banks.items():
        path.write_bytes(data)
    (RUN / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf8')
    print(json.dumps(outputs, indent=2))


if __name__ == '__main__':
    main()
