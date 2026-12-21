import json
from pathlib import Path

import pytest

from scripts.ms5a_report import wilson
from scripts.run_ms5a import SEEDS, digest, pairs, worlds


def test_pairs_require_both_and_complete_block():
    assert pairs([True, False, False, True] * 32) == 0
    assert pairs([True] * 104 + [False] * 24) == 52
    with pytest.raises(ValueError):
        pairs([True] * 127)


def test_frozen_readout():
    path = Path(__file__).resolve().parents[1] / 'reports/cognition/ms5a.json'
    data = json.loads(path.read_bytes())
    assert data['worlds'] == digest(json.dumps(worlds(), sort_keys=True).encode())
    for n, bounds in data['wilson95_percent_by_count_of_64'].items():
        assert wilson(int(n)) == bounds
    for seed in map(str, SEEDS):
        run = data['starts'][seed]
        assert run['meanings'] == 35 and not any(run['decoder_errors'].values())
        for family in ('direct', 'edge', 'reconnect', 'irrelevant'):
            cell = run['families'][family]
            diag = data['diagnostics'][seed][family]
            if family in ('edge', 'reconnect'):
                assert cell['structured'] == diag['missing_gold'] == 0
            for lang in ('en', 'es'):
                route = cell[lang]
                assert route['query'] == 64
                assert route['joint'] == (64 if family == 'direct' else 0)
                assert route['both'] == route['en'] == route['es']
                assert diag[lang]['lost_premise'] == (0 if family == 'direct' else 128)
                assert sum(diag[lang]['predicted_fact_count'].values()) == 128
