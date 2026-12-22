from collections import Counter

from scripts import s18_frames as f
from scripts.ms5_worlds import infer, worlds


MISSING = f.STATUS['missing'][0]
ES = {'older': 'es mayor', 'younger': 'es menor', 'heavier': 'pesa más', 'lighter': 'pesa menos'}


def _edges(row):
    q, x, _, _, y, _, _, _ = row['query']
    assert row['question'] == {'en': f'Who is {q}, {x} or {y}?', 'es': f'¿Quién {ES[q]}, {x} o {y}?'}
    edges, en, es = [], [], []
    for pred, a, _, _, b, _, sign, _ in row['facts']:
        assert sign == '+' and a in f.NAMES and b in f.NAMES
        assert pred in (q, {'older': 'younger', 'heavier': 'lighter'}[q])
        en.append(f'{a} is {pred} than {b}.')
        es.append(f'{a} {ES[pred]} que {b}.')
        edges.append((a, b) if pred == q else (b, a))
    assert row['passage'] == {'en': ' '.join(en), 'es': ' '.join(es)}
    assert row['group'] == 'people:' + '|'.join(sorted({name for edge in edges for name in edge}))
    direct = next((a for a, b in edges if {a, b} == {x, y}), MISSING)
    assert row['answer'] == (direct,)
    assert row['text'] == {'en': direct, 'es': f.STATUS['missing'][1] if direct == MISSING else direct}
    return edges


def test_worlds():
    rows = worlds()
    assert len(rows) == 512 and rows == worlds()
    for i, family in enumerate(('direct', 'edge', 'reconnect', 'irrelevant')):
        block = rows[128*i:128*(i+1)]
        assert {r['family'] for r in block} == {family}
        assert len({r['group'] for r in block}) == 64
        balance, orders, forks = Counter(), Counter(), Counter()
        for left, right in zip(block[::2], block[1::2]):
            assert left['query'] == right['query'] and left['group'] == right['group']
            q, x, _, _, y, _, _, _ = left['query']
            before, after = _edges(left), _edges(right)
            assert [e[0] for e in left['facts']] == [e[0] for e in right['facts']]
            winner = left['transitive']
            assert winner in (x, y)
            loser = y if winner == x else x
            balance[q, winner == x, left['facts'][0][0] == q] += 1
            orders[next(j for j, e in enumerate(before) if winner in e)] += 1
            changed = [(a, b) for a, b in zip(before, after) if a != b]
            if family in ('direct', 'irrelevant'):
                assert (winner, loser) in before
                assert len(before) == (1 if family == 'direct' else 2)
                assert right['transitive'] == (loser if family == 'direct' else winner)
            else:
                assert any(a == winner and (b, loser) in before for a, b in before)
                assert right['transitive'] == MISSING
                if family == 'edge':
                    assert len(before) == 2
                    forks[after[0][0] == after[1][0]] += 1
                else:
                    assert len(before) == 3 and len(changed) == 2
                    assert all(Counter(u) == Counter(v) for u, v in zip(zip(*before), zip(*after)))
                    continue
            assert len(changed) == 1 and changed[0][0] == changed[0][1][::-1]
        assert len(balance) == 8 and set(balance.values()) == {8}
        assert max(orders.values()) - min(orders.values()) <= 1
        if family == 'edge':
            assert forks == {True: 32, False: 32}


def test_infer_inverse_cycles_and_malformed_predictions():
    def event(pred, a, b, sign='+'):
        return (pred, a, '', '', b, '', sign, '')

    query = event('younger', 'A', 'C', '')
    facts = [event('older', 'A', 'B'), event('younger', 'C', 'B')]
    assert infer(facts, query) == 'C'
    assert infer(facts + [event('older', 'C', 'A')], query) == MISSING
    for bad in (None, (), ['bad'], event([], 'A', 'B'), event('older', '', 'B'),
                event('heavier', 'A', 'B'), event('older', 'A', 'B', '-')):
        assert infer([bad, facts[1]], query) == MISSING
        assert infer(facts, bad) == MISSING
    assert infer(None, query) == MISSING
