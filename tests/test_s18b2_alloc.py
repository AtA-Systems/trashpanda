import pytest

from scripts.s18b2_alloc import TASKS, WORDS, pools, edges, pilot_worlds

pytestmark = pytest.mark.unit


def test_disjoint_edge_pools():
    for task in TASKS:
        seen=set()
        for i in range(3):
            worlds=pools(task,i)
            assert len(set(worlds))==len(worlds)>=32
            links={edge for w in worlds for edge in edges(w)}
            assert seen.isdisjoint(links)
            if task in WORDS:
                assert len(links)==(18 if i==2 else 8)
            seen.update(links)


def test_excluded_world_never_sampled():
    prior={v[0] for v in pilot_worlds(set(),1).values()}
    for group in pilot_worlds(prior,10).values():
        assert not prior.intersection(group)
