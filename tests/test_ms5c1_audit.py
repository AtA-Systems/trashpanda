import json
from pathlib import Path

from scripts.ms5c1_audit import endpoints
from scripts.s18b_prepare import digest


def test_pair_exposure_ignores_direction_and_dimension():
    assert endpoints([2, 3, 0, 0, 4]) == endpoints([5, 4, 0, 0, 3])


def test_audit_preserves_primary_counts():
    folder = Path(__file__).resolve().parents[1]/'reports/cognition'
    raw = (folder/'ms5c1.json').read_bytes()
    audit = json.loads((folder/'ms5c1-audit.json').read_bytes())
    assert digest(raw) == audit['report']
    starts = json.loads(raw)['evaluation']['starts']
    assert audit['starts'].keys() == starts.keys()
    for seed, run in audit['starts'].items():
        assert run['code_disagreements'] == {'en': 0, 'es': 0}
        for family, strata in run['families'].items():
            assert sum(s['total'] for s in strata.values()) == 64
            gold = starts[seed]['families'][family]['selected']['counts']['gold']
            assert sum(s['correct'] for s in strata.values()) == gold
