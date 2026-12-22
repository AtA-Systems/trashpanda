from collections import Counter

from scripts import ms5_worlds as base
from scripts.ms5b_worlds import panels
from scripts.s18b_ground import grounded
from scripts.s18b_prepare import encode_rows, inventory


PAIRED = ('direct', 'independent', 'edge', 'reconnect', 'mixed', 'context')
FAMILIAR = ('polarity', 'roles', 'combined', 'sense', 'note', 'day', 'action')


def test_layout_and_18b_encoding():
    blocks = panels()
    assert tuple(blocks) == PAIRED + FAMILIAR
    assert blocks == panels()
    old = {r['group'] for r in base.worlds()}
    for key, rows in blocks.items():
        assert len(rows) == 128
        assert old.isdisjoint(r['group'] for r in rows)
        assert {r['family'] for r in rows} == {'context' if key == 'day' else key}
        for lang in ('en', 'es'):
            assert len({(r['passage'][lang], r['question'][lang]) for r in rows}) == 128
    # Fit a disposable codec on separate synthetic batches, never on the probes.
    labels, tokenizer = inventory(r for step in range(192000, 192064) for r in grounded(step))
    arrays = encode_rows([r for block in blocks.values() for r in block], labels, tokenizer)
    assert all(len(a) == 13 * 128 for a in arrays.values())


def test_matched_interventions():
    blocks = panels()
    groups = set()
    for key in PAIRED:
        rows = blocks[key]
        balance = Counter()
        for left, right in zip(rows[::2], rows[1::2]):
            assert left['group'] == right['group'] and left['group'] not in groups
            groups.add(left['group'])
            assert left['question'] == right['question'] and left['query'] == right['query']
            q, x, _, _, y, *_ = left['query']
            winner = left['transitive']
            assert winner in (x, y)
            loser = y if winner == x else x
            balance[q, winner == x, left['facts'][-1][0] == q] += 1
            for row in (left, right):
                assert row['transitive'] == base.infer(row['facts'], row['query'])
                if key not in ('direct', 'independent', 'context'):
                    assert row['answer'] == (base._MISSING,)
                else:
                    assert row['answer'] == (row['transitive'],)
            expected = {'direct': loser, 'independent': winner, 'context': winner}
            assert right['transitive'] == expected.get(key, base._MISSING)
            changes = [(a, b) for a, b in zip(left['facts'], right['facts']) if a != b]
            if key == 'context':
                assert not changes and len(left['facts']) == len(right['facts']) == 2
                intro, comparison = left['facts']
                name = comparison[1]
                assert intro == ('do', name, 'read', '', '', '', '+', 'for fun')
                for lang, ref in [('en', 'She'), ('es', 'Ella')]:
                    first, second = left['passage'][lang].split('. ')
                    assert first.startswith(name + ' ') and second.startswith(name + ' ')
                    assert comparison[4] not in first
                    assert right['passage'][lang] == first + '. ' + ref + second[len(name):]
            elif key == 'mixed':
                (a, b), = changes
                assert a[1:] == b[1:] and b[0] not in (q, base._INVERSE[q])
                assert (a[4] if a[0] == q else a[1]) == loser
                assert left['passage']['en'].count(a[0]) == 2
                assert right['passage']['en'].count(b[0]) == 1
                assert right['passage']['es'].count(base._ES[b[0]]) == 1
            elif key == 'reconnect':
                assert len(changes) == 2
                for i in (1, 4):
                    assert sorted(a[i] for a, _ in changes) == sorted(b[i] for _, b in changes)
            else:
                (a, b), = changes
                assert a[0] == b[0] and (a[1], a[4]) == (b[4], b[1])
                if key == 'independent':
                    assert {a[1], a[4]}.isdisjoint((x, y))
        assert len(balance) == 8 and set(balance.values()) == {8}
