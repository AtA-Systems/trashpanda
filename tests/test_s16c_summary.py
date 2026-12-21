"""Synthetic count exports only; no study inputs or scoring imports."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.acceptance

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 's16c_summary.py'
SYMBOLS = [f'{k}{i}' for k in 'ev' for i in range(8)]
TASKS = ('one', 'early', 'late', 'variables')
SOURCES = ('en', 'es', 'structured')


def comparison(flags, ref):
    pairs = list(zip(flags, ref, strict=True))
    return dict(total=len(flags), correct=sum(flags), reference=sum(ref),
                gains=pairs.count((True, False)), losses=pairs.count((False, True)))


def synthetic_report(gold, direct, tag, width):
    report = {}
    for style in ('C' if not width else 'CNR'):
        fresh = [tag != 'matched' or i % 2 == 0 for i in range(len(gold))]
        flags = fresh[:] if width == 256 else [True]*len(gold)
        if style == 'R':
            flags = [False]*len(gold)
            fresh = flags[:]
        paired = not direct and style != 'R'

        def row(ids):
            f, ref = [flags[i] for i in ids], [fresh[i] for i in ids]
            n = len(f)
            result = dict(total=n, meaning=sum(f), form=n, correct=sum(f), flags=f, terminated=n,
                          exhausted=0, missing=0, multiple=0, invalid=0, extra=0)
            if not direct:
                result.update(anchor_correct=n, anchor_agreement=sum(f), correct_given_anchor=sum(f))
            if paired:
                f, ref = f[1::2], ref[1::2]  # first answer is always correct
                result.update(pair_flags=f, pairs=len(f), both_correct=sum(f))
            if width:
                result['vs_fresh256'] = comparison(f, ref)
                if style == 'C':
                    result['vs_installed'] = comparison(f, [True]*len(f))
            return result

        main = report[style] = row(range(len(gold)))
        main['sample'] = [dict(gold=g, text='synthetic', exhausted=False) for g in gold[:2]]
        if style == 'R':
            main['subsets'] = {}
            for part in ('seen', 'held_out'):
                for kind in ('all', 'e', 'v'):
                    ids = [i for i, g in enumerate(gold) if (int(g[1]) % 2 == (g[0] == 'v')) == (part == 'seen')
                           and (kind == 'all' or g.startswith(kind))]
                    sub = main['subsets'][part+'_'+kind] = row(ids)
                    sub['vs_N'] = comparison(sub['flags'], [report['N']['flags'][i] for i in ids])
    return report


def export():
    reads = {}
    for task in TASKS:
        gold = (['v0', 'v1'] if task == 'variables' else ['e0', 'e1'])*128
        reads[task] = {s: dict(gold=gold, anchor=gold) for s in SOURCES}

    def snapshot(lang, tag='', width=None):
        return dict(direct=synthetic_report(SYMBOLS, True, tag, width), integrated={
            t: {f'{s}->{lang}': synthetic_report(reads[t][s]['gold'], False, tag, width)
                for s in SOURCES} for t in TASKS})

    refs, fits, macro = {}, {}, {}
    for p in ('13100', '13101', '13102'):
        refs[p] = dict(reads=reads, installed={l: snapshot(l) for l in ('en', 'es')})
        for w in (64, 128, 256, 512):
            for tag in ('terminal', 'matched'):
                for lang in ('en', 'es'):
                    fits.setdefault(f'{p}-{lang}-{w}', {})[tag] = snapshot(lang, tag, w)
                acc = 0.0 if w == 256 and tag == 'matched' else 1.0
                macro.setdefault(str(w), {})[tag] = {
                    group: {s: dict(blocks=n, paired_accuracy=acc) for s in 'CN'}
                    for group, n in [('language', 48), ('structured', 24)]}
    return dict(step=1000, generation=5, split='test', metadata={}, references=refs, fits=fits, macro=macro)


def test_cli(tmp_path):
    source, target = tmp_path / 'input.json', tmp_path / 'output.csv'
    source.write_text(json.dumps(export()))
    command = [sys.executable, str(SCRIPT), str(source), str(target)]
    subprocess.run(command, cwd=tmp_path, check=True)
    with target.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 13*(6+48*9)
    assert not any('sample' in k or 'flag' in k for k in rows[0])
    assert sum(r['tag'] == 'installed' and r['style'] == 'C' for r in rows) == 78
    assert any(r['source'] == 'direct' and r['subset'] == 'held_out_v' and r['vs_N_losses'] == '4' for r in rows)
    assert any(r['width'] == '64' and r['tag'] == 'matched' and r['vs_fresh256_gains'] == '128'
               and r['both_correct'] == '128' for r in rows)
    source.write_text('{"split":"test","split":"test"}')
    assert subprocess.run(command, cwd=tmp_path, capture_output=True).returncode == 2
    assert len(target.read_text().splitlines()) == len(rows)+1


def test_corruption(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from s16c_summary import summarize
    data = json.loads(json.dumps(export()))
    fit = data['fits']['13100-en-128']
    styles = fit['terminal']['integrated']['one']['en->en']
    sub = styles['R']['subsets']['seen_all']
    for obj, key, bad in [
        (data, 'generation', 4), (data, 'step', 999), (data, 'split', 'val'),
        (fit, 'matched', {}), (styles['C'], 'pairs', 127), (styles['N']['pair_flags'], 0, False),
        (styles['N'], 'form', 255), (styles['C'], 'anchor_correct', 0),
        (styles['C']['vs_installed'], 'losses', 1), (sub, 'total', 127),
        (sub['vs_N'], 'losses', 0), (sub['vs_fresh256'], 'gains', 1),
        (data['references']['13100']['reads']['early']['es']['gold'], 0, 'e3'),
        (data['fits']['13100-en-64']['matched']['direct']['R'], 'meaning', 1),
        (data['macro']['256']['matched']['language']['C'], 'paired_accuracy', 0.1),
    ]:
        old, obj[key] = obj[key], bad
        with pytest.raises(ValueError):
            summarize(data)
        obj[key] = old
