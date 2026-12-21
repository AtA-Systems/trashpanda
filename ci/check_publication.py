"""Validate the research record offline; --write regenerates only the two indexes."""
import argparse
import csv
from itertools import product
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / 'docs/research'
RECORD = RESEARCH / 'record'


def check_roads():
    path = ROOT / 'historical/reports/cognition/slot-fidelity'
    manifest = json.loads((path / 'complete.json').read_bytes())
    files = {'plan.json': manifest['plan'], **manifest['files']}
    required = {'plan.json', 'summary.json', *(f'seed-{i}.json' for i in range(3))}
    if set(files) != required:
        raise ValueError('12B evidence inventory changed')
    for name, expected in files.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'12B digest mismatch: {name}')
    summary = json.loads((path / 'summary.json').read_bytes())
    scores = [f"{summary['groups'][g]['scores']['anchor']:.2%}" for g in ('converge', 'fork')]
    pairs = summary['fork_pairs']['anchor']
    count = f"{pairs['both']}/{pairs['n']}"
    if (*scores, count) != ('96.88%', '46.53%', '20/576'):
        raise ValueError('12B measurements disagree with the published finding')
    print(f'12B: {scores[0]} convergent, {scores[1]} fork, {count} both correct')


def check_readers():
    path = ROOT / 'reports/cognition/18z-counts.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'd961a3563ae28f42c85d2ca85895dc867ec679e3c8b9d9a4601c1a531e93205b':
        raise ValueError('18Z aggregate digest mismatch')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = set(product('SWD', ('18001', '18002', '18003'), ('en', 'es'),
                           ('location', 'transfer', 'pos', 'sense', 'activity')))
    passage = dict.fromkeys('SWD', 0)
    answers = dict.fromkeys('SWD', 0)
    for row in rows:
        arm = row['arm']
        expected.remove((arm, row['start'], row['language'], row['family']))
        passage[arm] += sum(int(row[f'uh_frame_{i}']) for i in range(16))
        answers[arm] += int(row['answers_selected'])
    if expected or list(passage.values()) != [621, 725, 731] or list(answers.values()) != [986, 1128, 1151]:
        raise ValueError('18Z counts disagree with the published finding')
    print('18Z selected (paired passage / both answers): ' + ', '.join(
        f'{arm} {passage[arm]}/1920 / {answers[arm]}/1920' for arm in 'SWD'))


def indexes():
    experiments = ['# Experiment catalogue', '',
                   'Start with [the two roads](understand.md) or [check the results offline](reproduce.md). '
                   'Search by stable ID or topic. Reported means results exist, not that a test passed.', '',
                   '[MS1 prototype](record/COG-MS-001-Results.md) · [MS2 integration](record/COG-MS-002-Results.md) · '
                   '[14A–H evidence](../../historical/reports/cognition/ms2/README.md) · [Journal](journal.md)']
    journal = ['# Research journal', '',
               'Newest decision first. Entries preserve what we knew at the time, including failed controls and '
               'superseded plans. [Questions](record/Cognition-Questions.md) · [Findings](findings.md) · '
               '[Experiments](experiments.md)', '']
    studies = {}
    for page in sorted(RECORD.glob('COG-*.md')):
        text = page.read_text()
        title = text.splitlines()[0].removeprefix('# ')
        if page.stem.startswith('COG-J-'):
            if f'[{page.stem} · Journal]' not in text:
                raise ValueError(f'Missing journal ID: {page}')
            journal.insert(4, f'- [{title}](record/{page.name})')
        elif page.stem.startswith('COG-EXP-'):
            meta = re.findall(r'^\*\*(COG-EXP-\w+) · (MS\d+) · ([^*]+)\*\*', text, re.M)
            if len(meta) != 1 or meta[0][0] != page.stem:
                raise ValueError(f'Missing, duplicate or mismatched study ID: {page}')
            code, milestone, status = meta[0]
            if status != 'Deferred' and '](../../../historical/' not in text and '](../evidence/' not in text:
                raise ValueError(f'Missing evidence reference: {page}')
            title = re.sub(r'^(?:Experiment )?\d+\w* [·—] ', '', title)
            studies.setdefault(milestone, []).append(f'| [{code}](record/{page.name}) | {title} | {status} |')
    for milestone, rows in sorted(studies.items()):
        experiments.extend(['', f'## {milestone}', '', '| Study | Question | Status |', '| --- | --- | --- |', *rows])
    for name, lines in [('experiments', experiments), ('journal', journal)]:
        yield RESEARCH / f'{name}.md', '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    check_roads()
    check_readers()
    for path, content in indexes():
        if args.write:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError(f'Stale {path.name}: run python3 ci/check_publication.py --write')
    inventory = json.loads((ROOT / 'ci/wiki-import.json').read_text())
    for entry in inventory['pages'].values():
        if not (ROOT / entry['destination']).is_file():
            raise ValueError(f"Missing migrated page: {entry['destination']}")
    for page in [*RESEARCH.rglob('*.md'), ROOT / 'README.md', ROOT / 'CONTRIBUTING.md', ROOT / 'docs/start-here.md']:
        prose = re.sub(r'```.*?```|`[^`\n]+`', '', page.read_text(), flags=re.S)
        for dest in re.findall(r'\]\(([^)#\s]+)', prose):
            if '://' not in dest and not (page.parent / dest).exists():
                raise ValueError(f'Broken link from {page}: {dest}')
    print('Research indexes, page map and local links verified.')


if __name__ == '__main__':
    main()
