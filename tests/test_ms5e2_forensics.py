"""Regression checks on retrospective contrasts, not new acceptance criteria."""
import json

from scripts import ms5e2_forensics as f


def test_saved_evidence_and_exposure():
    r = f.audit()
    assert (json.dumps(r, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode() == f.OUTPUT.read_bytes()
    assert sorted(r['errors']) == [797,893,941,1156,1204,1228,7901]
    for cell, count in r['slots'].items():
        assert count['seventh_predicate'] == {'0':9216}
        assert count['different_fields'] == ({'5/6':7, '5/5':1} if cell == '18002-en' else {})
    assert all(v['controls']['reverse_ok'] and v['controls']['twin_ok'] and
               set(v['controls']['s_offsets']) == {53} for v in r['errors'].values())
    assert r['training']['by_layout']['B']['all'] == 5002
    assert r['training']['by_layout']['S']['all'] == 4998
    assert r['training']['by_layout']['B']['fifth_vector'] == 12
    assert r['training']['slot_five']['at52_prefix_-'] == 1
    assert not r['training']['slot_five']['at52_prefix_+']
    assert len(r['pocket']) == 36
    narrow = [v for v in r['pocket'].values() if v['features']['mentions']==4]
    assert len(narrow) == 24 and sum(v['failed'] for v in narrow) == 7
    assert all(not any(v['training_by_sign'].values()) for v in narrow)
    assert all(v['passed'] for v in r['four_mentions']['first_room'].values())


def test_two_earlier_room_contrasts():
    r = json.loads(f.OUTPUT.read_bytes())
    for failed, passed in [('893','845'),('7901','7997')]:
        first, second = (r['pocket'][i] for i in (failed,passed))
        assert first['failed'] and not second['failed']
        assert r['errors'][failed]['controls']['nearest'] == [3,int(passed),[10,22,34]]
        assert first['features'] == second['features']
        a,b = first['facts'],second['facts']
        assert a[3:] == b[3:]
        assert first['earlier_room'] != second['earlier_room']
        for row in (first,second):
            assert row['earlier_pattern'] == [row['earlier_room']]*3
        assert [x[:5]+x[6:] for x in a] == [x[:5]+x[6:] for x in b]
