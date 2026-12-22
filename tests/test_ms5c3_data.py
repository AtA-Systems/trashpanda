"""Check fresh MS5C.3 groups, bilingual prompts and symbolic targets only."""
from functools import lru_cache

import pytest

from scripts import ms5b2_data as b2, ms5c_worlds as c, ms5c1_plan as plan
from scripts import ms5c2_data as previous, ms5c3_data as data


@pytest.fixture(scope='module')
def history():
    # Reuse the exact historical rows and reservations inspected by history().
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plan, 'reserve', lru_cache(maxsize=1)(plan.reserve))
        patch.setattr(previous, 'panels', lru_cache(maxsize=1)(previous.panels))
        yield data.history()


def test_history_includes_both_splits_and_reservations(history):
    used, seen = history
    _, swaps, excluded = plan.reserve()
    assert excluded <= used
    for split in swaps.values():
        for groups in split.values():
            assert used.issuperset(groups)
    for panel in previous.panels():
        for rows in panel.values():
            for row in rows:
                assert row['group'] in used
                assert seen.issuperset(b2._prompts(row))


def test_fresh_panels_and_targets(history, monkeypatch):
    used, seen = history
    monkeypatch.setattr(data, 'history', lambda: (used.copy(), seen.copy()))
    assert data.SEEDS == (19018, 19019)
    # Force actual collisions with both seeds rather than excluding arbitrary groups.
    baseline = data.panels(set())
    extra = {panel[key][0]['group'] for panel in baseline for key in (*c.PRIMARY, *plan.CONTROLS)}
    forbidden = used | extra
    prompts = seen.copy()
    panels = data.panels(extra.copy())
    assert isinstance(panels, tuple) and len(panels) == 2
    for panel in panels:
        assert tuple(panel) == (*c.PRIMARY, *c.REGRESSION, *plan.CONTROLS)
        for key, rows in panel.items():
            assert len(rows) == 128
            for row in rows:
                ids = b2._prompts(row)
                assert prompts.isdisjoint(ids)
                prompts.update(ids)
                facts, query = row['facts'], row['query']
                assert row['answer'] == b2.data.resolve(facts, query)
                if key in c.PRIMARY:
                    assert row['transitive'] == c.base.infer(facts, query)
            if key in c.REGRESSION:
                continue
            for a, b in zip(rows[::2], rows[1::2]):
                assert a['group'] == b['group'] and a['group'] not in forbidden
                forbidden.add(a['group'])
                for row in (a, b):
                    people = {e[i] for e in (*row['facts'], row['query']) for i in (1, 4)}
                    assert row['group'] == b2._group(people)
                if key == 'direct':
                    assert len(people) == 4 and a['query'] == b['query']
                    assert {a['answer'], b['answer']} == {(a['query'][i],) for i in (1, 4)}
