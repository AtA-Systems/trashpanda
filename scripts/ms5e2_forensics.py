"""Post-hoc MS5E.2 analysis. Read saved argmax IDs and regenerate historical rows only."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import tokenizers

from . import ms5e2_language as gate
from .ms5c1_plan import pin
from .ms5d_data import require
from .s18b_prepare import digest, encode_text

ROOT = Path('reports/cognition')
OUTPUT = ROOT/'ms5e2-forensics.json'
PINS = {'ms5e2-language.json.gz': '713976736c639739d0431448418592eadecf04f24539887dda5974126e9475a6',
        'ms5e2-language.json': 'de07d13ae19731ae8c1f15c7a31980bd65f592e3f37c1ea6d5da0232bd340f35',
        'ms5e1-traces.json.gz': gate.ARCHIVE,
        'ms5e1-history.json': '824fa9075eed5e6ed4b412d268ac1f459864115715526ec4e7e77331ed15fef8'}


def load(name):
    raw = gate.checked(ROOT/name, PINS[name])
    return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw)


def features(facts, ids, period, noun):
    # Index from BOS = 0. Derive boundaries from actual unpadded frozen IDs.
    stops = [j for j,x in enumerate(ids) if x == period]
    require(len(stops) == 6 and stops[-1] == len(ids)-2, 'sentence boundaries')
    start = stops[3]+1
    span = ids[start:stops[4]+1]
    obj, color, room, sign = facts[4][2], facts[4][3], facts[4][5], facts[4][6]
    notebook = obj == 'notebook'
    require((noun in span) == notebook, 'notebook token mismatch')
    polarity = ''.join(f[6] for f in facts)
    return dict(signs=polarity, fifth_positive=sign == '+', fifth_positive_notebook=sign == '+' and notebook,
                start=start, noun=start+span.index(noun) if notebook else None, length=len(ids),
                adjacent=facts[3][5:7] == (room,'+') and sign == '+',
                same_room_next=facts[5][5] == room, negative_next=facts[5][6] == '-',
                mentions=sum(f[2] == obj for f in facts),
                role=''.join(sorted(f[6] for f in facts if f[2:4] == (obj,color))),
                positions=[j+1 for j,f in enumerate(facts) if f[2] == obj])


def strata(x):
    yield 'all'
    yield 'positives_'+str(x['signs'].count('+'))
    if x['signs'] == '+--++-':
        yield 'sign_vector'
    if x['adjacent']:
        yield 'adjacent'
    if not x['fifth_positive_notebook']:
        return
    yield 'fifth'
    yield f"fifth_offset_{x['noun']}"
    if x['adjacent']:
        yield 'fifth_adjacent'
        yield 'fifth_adjacent_role_'+x['role']
        yield 'fifth_adjacent_next_room_'+str(x['same_room_next'])
    if x['signs'] != '+--++-':
        return
    yield 'fifth_vector'
    if x['noun'] == 52:
        yield 'fifth_vector_52'
        yield 'fifth_vector_52_role_'+x['role']
        yield 'fifth_vector_52_mentions_'+str(x['mentions'])
        if x['mentions'] == 4:
            yield 'fifth_vector_52_four_length_'+str(x['length'])


def raw_differences(gold, grid, labels):
    require(len(grid) == 7 and len(gold) == 6, 'slot shape')
    require(all(len(row) == 8 and all(type(x) is int and 0 <= x < len(labels) for x in row)
                for row in grid), 'raw IDs')
    return [(i+1,j,a,labels[k]) for i,row in enumerate(gold)
            for j,(a,k) in enumerate(zip(row,grid[i],strict=True)) if a != labels[k]]


def training(tok, period, noun):
    rows = list(gate.inv.locations(0, 5000))
    history = load('ms5e1-history.json')['training']
    require(pin(rows) == history['polarity_sha256'], 'training stream drift')
    bins = defaultdict(Counter)
    local = Counter()
    exposure = Counter()
    for row in rows:
        facts = row['facts']
        if len(facts) != 6:
            continue
        ids = encode_text(tok, row['passage']['en'])
        x = features(facts, ids, period, noun)
        family = 'B' if x['signs'].count('+') == 3 else 'S'
        bins[family].update(strata(x))
        if x['noun'] == 52 and x['signs'][:4] == '+--+':
            exposure[facts[0][5], facts[4][5], facts[4][3], facts[4][6]] += 1
        if x['noun'] == 52:
            local[f"at52_{facts[4][6]}"] += 1
            if x['signs'][:4] == '+--+':
                local[f"at52_prefix_{facts[4][6]}"] += 1
        if x['signs'][:4] == '+--+':
            local['prefix_'+facts[4][6]] += 1
        if x['signs'] == '+--+--':
            local['predicted_vector'] += 1
    return dict(rows=len(rows), by_layout=bins, slot_five=local), exposure


def comparison(i, passages, tokens, errors):
    name, gold = passages[i]
    ids = tokens[i]
    same_fifth, suffix, prefix = [], [], []
    for j,(tag, other) in enumerate(passages):
        if j in errors or other[4] != gold[4] or len(tokens[j]) != len(ids):
            continue
        edits = [k for k,(a,d) in enumerate(zip(ids,tokens[j],strict=True)) if a != d]
        same_fifth.append((len(edits), j, edits))
        if gold[3:] == other[3:]:
            suffix.append(j)
        if gold[:5] == other[:5]:
            prefix.append(j)
    nearest = min(same_fifth, default=None)
    s = [j for j,(tag, other) in enumerate(passages) if '/S' in tag and other[3:] == gold[3:]]
    reverse = next(j for j,(_,f) in enumerate(passages) if f == gold[::-1])
    twin_tag = name[:-1] + ('1' if name[-1]=='2' else '2')
    twin = next(j for j,(tag,_) in enumerate(passages) if tag == twin_tag)
    return dict(same_fifth_length=len(same_fifth), nearest=nearest, exact_suffix_same_length=suffix,
                exact_prefix_same_length=prefix, s_suffix=s, reversed=reverse, reverse_ok=reverse not in errors,
                b_twin=twin, twin_ok=twin not in errors)


def audit():
    data = load('ms5e2-language.json.gz')
    report = load('ms5e2-language.json')
    old = load('ms5e1-traces.json.gz')['plan']
    labels = old['labels']
    tok = tokenizers.Tokenizer.from_str(old['codec_text'])
    period, noun, neg = map(tok.token_to_id, ('Ġ.', 'Ġnotebook', 'Ġnot'))
    require(None not in (period,noun,neg) and noun != neg, 'BPE vocabulary')
    passages, jobs = gate.panel()
    require(data['freeze'] == pin(data['plan']) == report['freeze'] and not report['passed'] and
            pin([(p,vars(c)) for p,c in jobs]) == data['plan']['panel'], 'panel drift')
    tokens = [encode_text(tok, gate.b.render(g,'en')) for _,g in passages]
    padded = gate.inputs(tok, passages, 'en')['passage']
    require(digest(padded.numpy().tobytes()) == data['plan']['inputs']['en']['passage']['sha'], 'BPE drift')
    errors = {}
    slots = {}
    for seed in map(str, gate.SEEDS):
        for lang in gate.LANGS:
            grids = data['raw'][seed][lang]['passage']
            diffs, blank = Counter(), Counter()
            for i,((name,gold),grid) in enumerate(zip(passages,grids,strict=True)):
                delta = raw_differences(gold, grid, labels)
                blank[str(grid[6][0])] += 1
                if delta:
                    diffs.update(f'{pos}/{col}' for pos,col,_,_ in delta)
                    require((seed,lang) == ('18002','en'), 'unexpected other start drift')
                    errors[i] = dict(name=name, delta=delta)
            slots[seed+'-'+lang] = dict(different_fields=diffs, seventh_predicate=blank)
    bins, held = defaultdict(Counter), defaultdict(Counter)
    history, exposure = training(tok, period, noun)
    pocket = {}
    rooms, groups = defaultdict(Counter), defaultdict(Counter)
    for i,((name,gold),ids) in enumerate(zip(passages,tokens,strict=True)):
        x = features(gold, ids, period, noun)
        shape = name.split('/')[-1][0]
        bins[shape].update(strata(x))
        if 'fifth_vector_52' in set(strata(x)):
            key = gold[0][5], gold[4][5], gold[4][3]
            group = '|'.join(sorted({' '.join(f[2:4]) for f in gold}))
            pocket[i] = dict(name=name, facts=gold, failed=i in errors, features=x, group=group,
                             earlier_room=key[0], earlier_pattern=[f[5] for f in gold[:3]],
                             training_by_sign={s:exposure[(*key,s)] for s in '+-'})
            if x['mentions'] == 4:
                status = 'failed' if i in errors else 'passed'
                rooms[key[0]][status] += 1
                groups[group][status] += 1
        if i in errors:
            held[shape].update(strata(x))
            controls = comparison(i, passages, tokens, errors)
            controls['s_offsets'] = [features(passages[j][1],tokens[j],period,noun)['noun']
                                     for j in controls['s_suffix']]
            errors[i].update(features=x, facts=gold, controls=controls)
    return dict(pins=PINS, tokens=dict(notebook=noun, negation=neg, period=period), slots=slots,
                panel=bins, failures=held, training=history, errors=errors, pocket=pocket,
                four_mentions=dict(first_room=rooms, groups=groups))


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--write']):
        raise SystemExit('usage: python -m scripts.ms5e2_forensics [--write]')
    result = audit()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode()
    if sys.argv[1:]:
        with OUTPUT.open('xb') as out:
            out.write(raw)
    else:
        require(OUTPUT.read_bytes() == raw, 'forensic receipt drift')
    print(OUTPUT, digest(raw))
