"""Retrospective multiset audit of retained MS5B.1 fact grids. No model calls."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .ms5b_worlds import panels
from .s18_frames import NAMES

OUT = Path('runs/ms5b1/out')
MANIFEST = Path('runs/ms5a/input/manifest.json')
PUBLIC = Path('reports/cognition/ms5b1.json')
REPORT = PUBLIC.with_stem('ms5b1-audit')
ARMS = ('whole', 'segmented')
FOCUS = ('action', 'note')
COMMAND = 'PYTHONPATH=.:src .venv/bin/python -m scripts.ms5b1_audit'


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'hash mismatch: {path}')
    return json.loads(data)


def classify(fact, gold):
    """Cross subject support with support for the entire non-subject tuple."""
    subject = fact[1]
    if subject in {g[1] for g in gold}:
        who = 'present'
    elif subject in NAMES:
        who = 'invented_name'
    else:
        who = 'blank' if not subject else 'non_name'
    fields = (0, 2, 3, 4, 5, 6, 7)
    if any(all(fact[i] == g[i] for i in fields) for g in gold):
        payload = 'gold_payload'
    elif all(any(fact[i] == g[i] for g in gold) for i in fields):
        payload = 'recombined'
    else:
        payload = 'off_support'
    return f'{who}:{payload}'


def diagnose(predicted, gold, focus=False):
    pred, target = Counter(predicted), Counter(gold)
    extra, missing = pred-target, target-pred
    new = {f for f in extra if f not in target}
    repeats = sum(extra[f] for f in target)
    c = Counter(observed=1, predicted=pred.total(), gold=target.total(),
                exact_rows=int(pred == target), extra_rows=int(bool(extra)),
                missing_rows=int(bool(missing)), missing=missing.total(),
                surplus=extra.total(), gold_repeats=repeats, unsupported=len(new),
                unsupported_repeats=extra.total()-repeats-len(new),
                unsupported_rows=int(bool(new)),
                unsupported_without_missing_rows=int(bool(new and not missing)),
                unsupported_and_missing_rows=int(bool(new and missing)),
                duplicate_only_rows=int(bool(extra and not new and not missing)))
    if focus:
        kinds = Counter(classify(f, target) for f in new)
        for who in ('present', 'invented_name', 'blank', 'non_name'):
            for payload in ('gold_payload', 'recombined', 'off_support'):
                key = f'{who}:{payload}'
                c[key] = kinds[key]
        c['invented_name_rows'] = int(any(f[1] in NAMES and f[1] not in {g[1] for g in target}
                                          for f in new))
        c['missing_subject_absent'] = sum(n for g, n in missing.items()
                                          if not any(f[1] == g[1] for f in pred))
    return c


def count(items, rows, labels, focus):
    counts = Counter(rows=0, overflow=0)
    for item, row in zip(items, rows, strict=True):
        counts['rows'] += 1
        if item['overflow']:
            counts['overflow'] += 1
            continue  # retained placeholder is not a prediction
        grid = item['grid']
        if len(grid) != 8 or any(len(slot) != 8 for slot in grid):
            raise ValueError('unexpected retained grid shape')
        facts = [tuple(labels[x] for x in slot) for slot in grid[:-1] if labels[slot[0]]]
        counts.update(diagnose(facts, row['facts'], focus))
    return counts


def result(c):
    if not c['observed']:
        return dict(rows=c['rows'], overflow=c['overflow'], observed=0, diagnostics=None)
    return dict(c)


def audit():
    summary = json.loads(PUBLIC.read_bytes())
    if json.loads((OUT/'summary.json').read_bytes()) != summary:
        raise ValueError('return summary differs from public record')
    manifest_hash = '64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8'
    labels = checked(MANIFEST, manifest_hash)['labels']
    worlds = panels()
    if sha256(json.dumps(worlds, sort_keys=True).encode()).hexdigest() != summary['worlds']:
        raise ValueError('MS5B.1 labels changed')
    hashes = {seed: run['sha256'] for seed, run in summary['starts'].items()}
    if set(hashes) != {'18001', '18002', '18003'}:
        raise ValueError('unexpected starts')
    totals = {f: {a: Counter() for a in ARMS} for f in worlds}
    cells = []
    for seed, digest in hashes.items():
        raw = checked(OUT/f'{seed}.json', digest)
        for lang in ('en', 'es'):
            for family, rows in worlds.items():
                for arm, items in zip(ARMS, raw[lang][family], strict=True):
                    c = count(items, rows, labels, family in FOCUS)
                    cells.append(dict(seed=seed, language=lang, family=family, arm=arm, **result(c)))
                    totals[family][arm].update(c)
    return dict(command=COMMAND, manifest_sha256=manifest_hash, worlds_sha256=summary['worlds'],
                return_sha256=hashes, cells=cells,
                pooled={f: {a: result(c) for a, c in arms.items()} for f, arms in totals.items()})


def markdown(report):
    pooled = report['pooled']
    lines = ['# MS5B.1 retained fact audit', '',
             'Retrospective, descriptive only. Each arm has 128 passages × two input languages × '
             'three starts per family. These are repeated predictions, not independent trials or '
             'the paired scores in the original decision. No new panel, training or inference.', '',
             '## Surplus and missing records', '',
             'Exclude the final query slot and blank predicates. Match full eight-field tuples '
             'as multisets within each row. Surplus = extra copies of gold tuples + distinct '
             'unsupported tuples + further copies of those unsupported tuples. Missing counts '
             'unmatched gold occurrences separately. Overflow hides the entire fact grid; all '
             'diagnostics exclude those rows (— / null if none observable).', '',
             '|Family|Arm|Observed|Overflow|Exact rows|Extra rows|Surplus|Gold repeats|Unsupported distinct|Unsupported repeats|Missing rows|Missing|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for family, arms in sorted(pooled.items()):
        for arm in ARMS:
            c = arms[arm]
            keys = ('observed', 'overflow', 'exact_rows', 'extra_rows', 'surplus', 'gold_repeats',
                    'unsupported', 'unsupported_repeats', 'missing_rows', 'missing')
            lines.append(f'|{family}|{arm}|' + '|'.join(str(c.get(k, '—')) for k in keys) + '|')
    lines += ['', '## Action and note: what changed?', '',
              'Count each distinct unsupported tuple once per row. A present subject is a person '
              'in that row’s gold facts; an invented name is a known name absent from them. '
              'Blank and non-name subjects are separate. A gold payload matches all seven other '
              'fields together: with a present subject this is a wrong binding to another '
              'person’s payload. Recombined means each field occurs in its column but not together; '
              'off support means at least one field is absent from its gold column.', '',
              '|Family|Arm|Subject|Gold payload|Recombined|Off support|',
              '|---|---|---|---:|---:|---:|']
    for family in FOCUS:
        for arm in ARMS:
            c = pooled[family][arm]
            for who in ('present', 'invented_name', 'blank', 'non_name'):
                lines.append(f'|{family}|{arm}|{who}|{c[who+":gold_payload"]}|'
                             f'{c[who+":recombined"]}|{c[who+":off_support"]}|')
    for family in FOCUS:
        c = pooled[family]['segmented']
        lines += ['', f'**{family.title()}, segmented:** {c["unsupported_without_missing_rows"]} '
                  f'rows added unsupported facts while retaining every gold fact; '
                  f'{c["unsupported_and_missing_rows"]} also missed gold. '
                  f'{c["duplicate_only_rows"]} failed solely through exact repetition. '
                  f'{c["invented_name_rows"]} rows introduced an absent name. Of {c["missing"]} '
                  f'missing facts, {c["missing_subject_absent"]} lacked the subject entirely; '
                  'the others had that subject somewhere in the predicted subject column.']
    lines += ['', 'Removing identical copies alone would leave unsupported facts and cannot '
              'restore missing ones. The grids do not establish why these errors occurred or '
              'which sentence produced them.', '', '## Offline reproduction', '',
              'From the repository root with retained `runs/ms5b1/out/` and '
              '`runs/ms5a/input/manifest.json`. The runner checks the returned summary against '
              '`reports/cognition/ms5b1.json`, verifies each return, manifest and regenerated '
              'MS5B.1 label panel by SHA-256, and records hashes and per-start/language cells '
              'in `ms5b1-audit.json`. Omit `--check` to regenerate both reports.', '', '```sh',
              COMMAND+' --check', 'PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_ms5b1_audit.py', '```', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    report = audit()
    for suffix, text in [('.json', json.dumps(report, indent=2, sort_keys=True)+'\n'),
                         ('.md', markdown(report))]:
        path = REPORT.with_suffix(suffix)
        if args.check:
            if path.read_bytes() != text.encode():
                raise SystemExit(f'audit mismatch: {path}')
        else:
            path.write_bytes(text.encode())
