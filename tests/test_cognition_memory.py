from dataclasses import replace

import pytest
import torch

from trashpanda.cognition.interfaces import Context, Slots, Wire, WriteProposal
from trashpanda.cognition.memory import Record, Store

pytestmark = pytest.mark.unit


def encoder(record):
    x = torch.zeros(1, 8, 32)
    x[0, 0, 0] = 1
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[0, 0] = True
    return Slots(x, mask)


def test_scope_supersession_and_exact_ties(tmp_path):
    fact = Record('a', 'fact', 'e0', 'v0', 'fixture', 1)
    unrelated = Record('b', 'fact', 'e1', 'v0', 'fixture', 1)
    other = Record('0-other', 'episode', 'e0', 'v7', 'fixture', 1, 'other')
    future = replace(other, id='0-future', time=5, session='ours')
    point = torch.eye(32)[0]
    path = tmp_path / 'memory.db'
    with Store(path, Wire(), encoder, encoder_id='v1', anchor='anchor') as store:
        store.seed([unrelated, future, other, fact])
        assert store.retrieve(point, Context('ours', 'q', 1)).ids == ('a', 'b')
        assert store.retrieve(torch.zeros(32), Context('ours', 'q', 1)).ids == ()
        store.update_fact(replace(fact, id='c', value='v2', time=2, supersedes='a'))
        assert store.retrieve(point, Context('ours', 'q', 2)).ids == ('b', 'c')
        assert store.retrieve(point, Context('ours', 'q', 1)).ids == ('a', 'b')
        store.rebuild(encoder, 'v2', anchor='anchor')
    with pytest.raises(ValueError, match='identity'):
        Store(path, Wire(), encoder, encoder_id='v1', anchor='anchor')


def test_write_transaction_replay_and_snapshot(monkeypatch):
    context = Context('s', 'ep', 1)
    proposal = WriteProposal('e0', 'v0', 'fixture', False)
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='anchor', writable=True) as store:
        insert = store._insert
        def fail(record):
            insert(record)
            raise OSError('fault before commit')
        monkeypatch.setattr(store, '_insert', fail)
        with pytest.raises(OSError):
            store.commit(context, (proposal,))
        assert not store.snapshot()['records']
        monkeypatch.setattr(store, '_insert', insert)
        ids = store.commit(context, (proposal,))
        assert ids == store.commit(context, (proposal,))
        with pytest.raises(ValueError, match='Conflicting'):
            store.commit(context, (replace(proposal, value='v1'),))
        snap = store.snapshot()
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='anchor', writable=True) as store:
        with pytest.raises(ValueError, match='hash'):
            store.restore(dict(snap, identity='wrong'))
        store.restore(snap, expected=snap['identity'])
        assert store.commit(context, (proposal,)) == ids
        assert store.snapshot() == snap
        assert store.retrieve(torch.eye(32)[0], Context('s', 'later', 2)).ids == ids
        assert not store.retrieve(torch.eye(32)[0], Context('other', 'later', 2)).ids
