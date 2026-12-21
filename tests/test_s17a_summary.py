"""Synthetic 17A evaluator exports only."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pytest

pytestmark = pytest.mark.acceptance

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 's17a_summary.py'
sys.path.insert(0, str(SCRIPT.parent))
try:
    import s17a_summary as summary
finally:
    sys.path.pop(0)


def route(system, arm, task):
    n = {('diverse', 'one'): 64, ('limited', 'early'): 32}.get((arm, task), 0)
    flags = [True] * n + [False] * (128 - n)
    row = {key: flags.copy() for key in summary.METRICS}
    row['form'] = [True] * 128
    if system == 'bridge':
        row.update({key: [False] * 128 for key in summary.DIAGNOSTICS})
        row['cosine'] = [0.25] * 128
    return row


def synthetic():
    starts = {}
    for start in summary.STARTS:
        systems = starts[start] = {}
        for system in summary.SYSTEMS:
            arms = systems[system] = {}
            for arm in summary.ARMS:
                tags = arms[arm] = {}
                for tag in summary.TAGS:
                    tags[tag] = {c: {t: {d: route(system, arm, t) for d in summary.DIRECTIONS}
                                     for t in summary.TASKS} for c in summary.CONDITIONS}
    return {'metadata': 'not for export', 'starts': starts}


class SummaryTest(unittest.TestCase):
    def test_cli_and_pairing(self):
        payload = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'input.json', Path(tmp) / 'output.json'
            src.write_text(json.dumps(payload))
            subprocess.run([sys.executable, SCRIPT, src, dst], check=True)
            result = json.loads(dst.read_text())
        self.assertEqual(result, summary.summarize(payload))
        self.assertNotIn('not for export', json.dumps(result))
        score = result['scores']['bridge']['terminal']['diverse']['full']
        self.assertEqual(score['means']['joint'], .125)
        self.assertEqual(score['by_direction']['es->en']['means']['cosine'], .25)
        self.assertEqual(score['by_start']['2']['means']['form'], 1)
        diff = result['contrasts']['bridge']['terminal']['full']
        self.assertEqual(diff['delta'], .0625)
        self.assertEqual(diff['gains'], 64 * 12)
        self.assertEqual(diff['losses'], 32 * 12)
        self.assertEqual(diff['by_task']['early']['delta'], -.25)
        lo, hi = diff['ci95']
        self.assertLess(lo, .04)
        self.assertGreater(hi, .085)
        cross = result['contrasts']['bridge_minus_control']['matched']['question']
        self.assertEqual(cross['ci95'], [0, 0])

    def test_reject_corruption(self):
        payload = synthetic()
        start = payload['starts']['0']
        tags = start['bridge']['limited']
        row = start['control']['limited']['terminal']['full']['one']['en->en']
        for obj, key, bad in [
            (payload['starts'], '1', {}), (tags, 'matched', start['bridge']['diverse']['matched']),
            (row, 'form', [1] * 128), (row, 'meaning', [False] * 127),
            (row, 'joint', [True] * 128), (row, 'agreement', [True] * 128),
            (tags['matched']['full']['one']['es->es'], 'cosine', [float('nan')] * 128),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                old, obj[key] = obj[key], bad
                try:
                    summary.summarize(payload)
                finally:
                    obj[key] = old
        routes = start['control']['limited']['terminal']['full']['one']
        for dst in ('en', 'es'):
            routes['en->' + dst]['both_languages'] = [True] * 128
        with self.assertRaisesRegex(ValueError, 'both_languages'):
            summary.summarize(payload)
        row['extra'] = []
        with self.assertRaisesRegex(ValueError, 'keys'):
            summary.summarize(payload)
