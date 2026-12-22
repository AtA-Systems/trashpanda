"""Fast receipt and rejection checks. Full CPU replay: python -m scripts.ms5_history_check."""
import json

import pytest

from scripts import ms5_history_check as audit


def test_receipt_matches_historical_sources():
    reports = audit.reports()
    result = json.loads(audit.OUTPUT.read_bytes())
    assert result['source_sha256'] == audit.PINS
    assert result['ordered_rows_match'] is True
    train = result['training']
    assert train['manifest_sha256'] == reports['18ab/aggregates']['setup']['manifest_sha256']
    assert train['bank_rechecked'] is False
    assert train['steps'] * train['batch'] == 80000
    assert train['rows'] == 20000
    inventory = reports['ms5e1-inventory']
    assert result['training_stats'] == inventory['training']
    assert result['retention_stats'] == inventory['retention']
    assert result['keys_checked'] == len(inventory['keys']) == 176
    for field in ('unseen_after_training', 'unseen_after_retention'):
        assert result[field] == inventory[field]
    panels = result['panels']
    assert sum(p['rows'] for p in panels.values()) == 1408
    assert {k: p['polarity_sha256'] for k, p in panels.items()} == inventory['retention']['panel_hashes']
    assert panels['B.1']['full_sha256'] == [reports['ms5b1']['worlds']]
    assert panels['B.2']['full_sha256'] == [reports['ms5b2']['fit']['info']['panels']]
    assert panels['C.1']['full_sha256'] == reports['ms5c1-plan']['reader']
    assert panels['C.4']['full_sha256'] == [reports['ms5c4']['receipt']['panel']]
    for label, source in [('B.2b', reports['ms5b2b']['fit']), ('C.2', reports['ms5c2']['inventory']),
                          ('C.3', reports['ms5c3']['inventory'])]:
        assert panels[label]['full_sha256'] == [source['panels'][k] for k in ('validation', 'confirmation')]


def test_report_drift_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    (tmp_path / '18ab').mkdir()
    (tmp_path / '18ab/aggregates.json').write_text('{}')
    with pytest.raises(ValueError, match='18ab/aggregates'):
        audit.reports()


def test_order_sensitive_even_when_counts_agree():
    rows = [dict(question='a'), dict(question='b')]
    with pytest.raises(ValueError, match='ordered polarity'):
        audit.compare('B.1', rows, rows[::-1])


def test_ledger_counts_mentions_not_facts_and_checks_both_languages():
    item = 'the blue pencil case'
    row = dict(group='items:' + item, query=('at', '', 'pencil case', 'blue'),
               facts=[('at', '', 'pencil case', 'blue', '', room) for room in ('X', 'Y')],
               passage={'en': 'a', 'es': 'b'}, question={'en': 'c', 'es': 'd'})
    other = dict(row, question={'en': 'c', 'es': 'e'})
    stats, _, _, queries, mentions, pairs = audit.ledger([row, other])
    assert stats['prompts'] == 3 and stats['passages'] == 2
    assert queries[item] == mentions[item] == 2
    assert pairs[item] == {frozenset(('X', 'Y'))}
    with pytest.raises(ValueError, match='group membership'):
        audit.ledger([dict(row, group='items:the red box')])

    # Same-room contradictory distractor still consumes the passage pair.
    extra = [('at', '', 'box', 'red', '', 'X', sign) for sign in ('+', '-')]
    broad = dict(row, facts=row['facts'] + extra, group=row['group'] + '|the red box')
    assert audit.ledger([broad])[-1]['the red box'] == pairs[item]
    with pytest.raises(ValueError, match='rooms per passage'):
        audit.ledger([dict(row, facts=row['facts'][:1])])
