"""Replay saved MS5E.0 single grids with the direct evidence oracle, without inference."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

from . import s18_frames as frames
from .s18b_data import resolve

SOURCE_SHA256 = '43363692883f9777542574bc756983747c3d6529c8dc7fe0e550e425be54c956'
OBJECTS = ('box', 'key', 'backpack', 'ribbon')
COLORS = ('red', 'blue', 'green', 'white')
KEYS = tuple(product(OBJECTS, COLORS))
ROOMS = ('the kitchen', 'the bedroom')
NOUNS, HUES, PLACES = (set(dict(bank)) for bank in (frames.OBJECTS, frames.COLORS, frames.ROOMS))


def classify(extra, gold):
    """Classify an occupied extra against the full at-event vocabulary, not the 16 keys."""
    if extra == gold:
        return 'duplicate'
    pred, agent, noun, hue, recipient, place, sign, value = extra
    if (pred != 'at' or agent or recipient or value or noun not in NOUNS or hue not in HUES
            or place not in PLACES or sign not in ('+', '-')):
        return 'malformed'
    return 'invented_valid'


def panel():
    # Frozen single-row order in ms5e0.probes; no model or tensor imports.
    for i, (noun, hue) in enumerate(KEYS):
        for room in ROOMS:
            for x, c in ((noun, hue), (OBJECTS[(i // 4 + 1) % 4], hue),
                         (noun, COLORS[(i + 1) % 4])):
                yield i, ('at', '', x, c, '', room, '+', '')


def review_cell(obs, labels):
    def event(ids):
        if len(ids) != 8 or not all(type(i) is int and 0 <= i < len(labels) for i in ids):
            raise ValueError('invalid event')
        return tuple(labels[i] for i in ids)

    queries = list(map(event, obs['queries']))
    if queries != [('at', '', x, c, '', '', '', '') for x, c in KEYS]:
        raise ValueError('saved keys differ from panel')
    passages = {}
    for row, (grid, (i, gold)) in enumerate(zip(obs['single'], panel(), strict=True)):
        if len(grid) != 8 or event(grid[-1]) != queries[i]:
            raise ValueError(f'query drift at row {row}')
        slots = tuple(map(event, grid[:-1]))
        saved, indices = passages.setdefault(gold, (slots, {}))
        if saved != slots:
            raise ValueError(f'query-dependent fact slots at row {row}')
        indices[i] = row

    counts = Counter(duplicate=0, malformed=0, invented_valid=0)
    malformed = Counter(missing=0, wrong_type=0)
    examples = {}
    details = []
    original = expanded = 0
    for gold, (slots, indices) in passages.items():
        if len(indices) != 3:
            raise ValueError('expected three distinct queries per passage')
        occupied = {j: f for j, f in enumerate(slots) if f[0]}
        gold_slot = next((j for j, f in occupied.items() if f == gold), None)
        extras = []
        for j, fact in occupied.items():
            if j == gold_slot:
                continue
            kind = classify(fact, gold)
            counts[kind] += 1
            extra = dict(slot=j, fact=fact, kind=kind)
            if kind == 'malformed':
                reason = 'missing' if any(not fact[k] for k in (2, 3, 5, 6)) else 'wrong_type'
                malformed[reason] += 1
                extra['reason'] = reason
            extras.append(extra)
            examples.setdefault(kind, dict(gold=gold, **extra))

        # Do not clean malformed facts or deduplicate before replaying the original oracle.
        false_rooms = []
        for i, query in enumerate(queries):
            if query[2:4] == gold[2:4]:
                continue
            answer, = resolve(occupied.values(), query)
            if answer in PLACES:
                false_rooms.append(dict(key=query[2:4], room=answer, original_row=indices.get(i)))
                original += i in indices
                expanded += 1
        details.append(dict(gold=gold, gold_slot=gold_slot, extras=extras,
                            exact_facts=gold_slot is not None and not extras,
                            original_rows=list(indices.values()), false_rooms=false_rooms))
    return dict(distinct_passages=len(details), saved_query_matches=len(obs['single']),
                invariant_fact_grids=len(details), gold_preserved=sum(p['gold_slot'] is not None for p in details),
                exact_facts=sum(p['exact_facts'] for p in details),
                extras=dict(counts), malformed_reasons=dict(malformed), examples=examples,
                original_irrelevant=dict(rows=64, false_rooms=original),
                all_other_saved_keys=dict(rows=480, false_rooms=expanded), passages=details)


def replay(source):
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError('not the frozen MS5E.0 report')
    report = json.loads(content)
    cells = {seed: {lang: review_cell(obs, report['freeze']['labels']) for lang, obs in block.items()}
             for seed, block in report['raw'].items()}
    return dict(source_sha256=SOURCE_SHA256, index_base=0, shape='single', cells=cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args(argv)
    payload = (json.dumps(replay(args.source), sort_keys=True, indent=2) + '\n').encode()
    try:
        with args.dest.open('xb') as out:
            out.write(payload)
    except FileExistsError:
        if args.dest.read_bytes() != payload:
            raise ValueError('existing review differs; refusing to overwrite')


if __name__ == '__main__':
    main()
