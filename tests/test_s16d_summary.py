"""Synthetic 16D exports only."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pytest

pytestmark = pytest.mark.acceptance

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 's16d_summary.py'
sys.path.insert(0, str(SCRIPT.parent))
try:
    from s16d import CONDITIONS, CONFIGS, LANGS, PAIRS, PARENTS, TASKS
    from s16d_summary import summary
finally:
    sys.path.pop(0)


def cell():
    flags = {k: [False] * PAIRS for k in ('meaning', 'form', 'joint', 'anchor')}
    return dict(flags, single=0, without_eos=0)


def synthetic():
    parents = {}
    for parent in PARENTS:
        configs = parents[str(parent)] = {}
        for name in CONFIGS:
            configs[name] = {
                c: {task: {f'{a}->{b}': cell() for a in LANGS for b in LANGS} for task in TASKS}
                for c in (('C',) if name == 'installed' else CONDITIONS)}
    return {'metadata': 'synthetic', 'parents': parents}


class SummaryTest(unittest.TestCase):
    def test_cli(self):
        data = synthetic()
        configs = data['parents']['13100']
        for name, hits in [('compact', [0, 1, 2]), ('fresh', [1, 3]), ('installed', [3])]:
            flags = configs[name]['C']['one']['en->es']
            flags.update(single=2 * len(hits), without_eos=2 * PAIRS)
            for i in hits:
                flags['joint'][i] = flags['meaning'][i] = flags['form'][i] = True
            flags['meaning'][4] = flags['form'][5] = flags['anchor'][6] = True
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'input.json', Path(tmp) / 'output.csv'
            src.write_text(json.dumps(data))
            subprocess.run([sys.executable, SCRIPT, src, dst], check=True)
            with dst.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            src.write_text('{"parents":{},"parents":{}}')
            result = subprocess.run([sys.executable, SCRIPT, src, dst], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('duplicate JSON key', result.stderr)
        index = {(r['parent'], r['config'], r['condition'], r['task'], r['direction']): r for r in rows}
        self.assertEqual(len(index), len(rows))
        self.assertEqual(len(rows), 3 * ((len(CONFIGS) - 1) * 3 + 1) * 4 * 4)
        row = index['13100', 'compact', 'C', 'one', 'en->es']
        self.assertEqual([row[k] for k in ('total', 'joint', 'meaning', 'form', 'anchor')],
                         ['128', '3', '4', '4', '1'])
        self.assertEqual((row['single'], row['without_eos']), ('6', '256'))
        for ref, expected in [('compact', ('0', '0')), ('fresh', ('2', '1')), ('installed', ('3', '1'))]:
            self.assertEqual((row[f'vs_{ref}_gains'], row[f'vs_{ref}_losses']), expected)
        for c in ('N', 'P'):
            row = index['13100', 'compact', c, 'one', 'en->es']
            self.assertEqual((row['vs_installed_gains'], row['vs_installed_losses']), ('', ''))
            self.assertEqual(row['vs_fresh_losses'], '0')

    def test_invalid_exports(self):
        data = synthetic()
        parents = data['parents']
        configs = parents['13100']
        conditions = configs['compact']
        tasks = conditions['C']
        directions = tasks['one']
        flags = directions['en->en']
        for obj, key in [(parents, '13100'), (configs, 'fresh'), (conditions, 'P'),
                         (tasks, 'early'), (directions, 'es->en'), (flags, 'anchor'),
                         (flags, 'single'), (flags, 'without_eos')]:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                old = obj.pop(key)
                summary(data)
            obj[key] = old
        for obj, key, value in [(configs['installed'], 'N', tasks), (flags, 'extra', []),
                                (flags, 'anchor', [0] * PAIRS), (flags, 'form', 'x' * PAIRS),
                                (flags, 'meaning', [False] * (PAIRS - 1)), (tasks, 'one', []),
                                (flags, 'single', True), (flags, 'single', -1), (flags, 'single', 1),
                                (flags, 'without_eos', 2 * PAIRS + 1), (flags, 'without_eos', 0.0),
                                (flags, 'joint', [True] * PAIRS)]:
            old = obj.get(key)
            obj[key] = value
            with self.subTest(invalid=key), self.assertRaises(ValueError):
                summary(data)
            if old is None:
                del obj[key]
            else:
                obj[key] = old
