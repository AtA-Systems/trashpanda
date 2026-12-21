"""Small synthetic grids and portable consistency checks; no retained inputs needed."""
import json
from collections import Counter
from hashlib import sha256

import pytest

from scripts import ms5b1_audit as audit


A = ('do', 'Nora', 'draw', '', '', '', '+', 'for fun')
B = ('do', 'Olga', 'read', '', '', '', '+', 'for practice')


def test_surplus_is_multiset_difference_not_slot_count_delta():
    wrong = ('do', 'Nora', *B[2:])
    c = audit.diagnose([A, A, A, wrong, wrong], [A, A, B], True)
    assert (c['surplus'], c['gold_repeats'], c['unsupported'], c['unsupported_repeats']) == (3, 1, 1, 1)
    assert c['present:gold_payload'] == c['missing_subject_absent'] == c['missing'] == 1
    assert c['unsupported_and_missing_rows'] == 1
    assert audit.diagnose([A, A, B], [A, B])['duplicate_only_rows'] == 1
    assert audit.diagnose([B, A], [A, B])['exact_rows'] == 1


def test_name_and_payload_support_are_independent():
    facts = [('do', who, *A[2:]) for who in ('Zoe', 'at', '')]
    facts.extend([(*A[:-1], B[-1]), (*B[:-1], '')])
    c = audit.diagnose(facts, [A, B], True)
    for who in ('invented_name', 'non_name', 'blank'):
        assert c[who+':gold_payload'] == 1
    assert c['present:recombined'] == c['present:off_support'] == 1
    assert c['missing'] == 2 and c['missing_subject_absent'] == 0


def test_overflow_is_unobservable_and_query_is_not_a_fact():
    row = {'facts': [A]}
    bad = {'overflow': True}
    labels = ['', *A]
    slot = list(range(1, 9))
    good = {'overflow': False, 'grid': [slot] + [[0]*8]*6 + [slot]}
    assert audit.result(audit.count([bad], [row], labels, True)) == {
        'observed': 0, 'overflow': 1, 'rows': 1, 'diagnostics': None}
    c = audit.count([bad, good], [row, row], labels, True)
    assert c['observed'] == c['exact_rows'] == c['gold'] == c['predicted'] == 1
    assert c['missing'] == c['surplus'] == 0
    with pytest.raises(ValueError):
        audit.count([good], [], labels, True)


def test_hash_rejects_mismatch():
    digest = sha256(audit.PUBLIC.read_bytes()).hexdigest()
    assert audit.checked(audit.PUBLIC, digest)['starts']
    with pytest.raises(ValueError, match='hash mismatch'):
        audit.checked(audit.PUBLIC, '0'*64)


def test_published_cells_reconcile_without_private_files():
    report = json.loads(audit.REPORT.read_bytes())
    public = json.loads(audit.PUBLIC.read_bytes())
    assert report['return_sha256'] == {s: r['sha256'] for s, r in public['starts'].items()}
    assert report['worlds_sha256'] == public['worlds']
    assert audit.markdown(report) == audit.REPORT.with_suffix('.md').read_text()
    for family, arms in report['pooled'].items():
        for arm, pooled in arms.items():
            cells = [c for c in report['cells'] if c['family'] == family and c['arm'] == arm]
            assert len(cells) == 6
            totals = Counter()
            for c in cells:
                ref = public['starts'][c['seed']]['cells'][c['language']][family]
                assert c['overflow'] == (ref['overflow'] if arm == 'segmented' else 0)
                assert c['observed'] + c['overflow'] == c['rows'] == 128
                if not c['observed']:
                    assert c['diagnostics'] is None and 'missing' not in c
                else:
                    assert c['surplus'] == c['gold_repeats'] + c['unsupported'] + c['unsupported_repeats']
                    assert c['predicted'] - c['surplus'] == c['gold'] - c['missing']
                    if family in audit.FOCUS:
                        assert sum(v for k, v in c.items() if ':' in k) == c['unsupported']
                        assert c['exact_rows'] == ref['facts'][audit.ARMS.index(arm)]
                totals.update({k: v for k, v in c.items() if isinstance(v, int)})
            assert dict(totals) == pooled
