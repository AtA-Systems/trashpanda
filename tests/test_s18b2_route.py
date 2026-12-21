"""Synthetic concept IDs and token offsets only; no frames or panel inputs."""
import pytest
import torch
import torch.nn.functional as F

from scripts.s18b2_route import check_one_hot, field_mask, hard_ids, mask_links, route

pytestmark = pytest.mark.unit

C, PLUS, NEG = 40, 2, 3
A, B, D, X, Y, RED, BLUE, R, S = range(4, 13)
AT, GIVE, SENSE, STUDY, COOK, OLDER, YOUNGER, DO, NOTE, CONTEXT = range(13, 23)
ACTION, REASON, BOTH, DAY, G, H, I, J = range(23, 31)


def fact(p, a=0, x=0, c=0, b=0, r=0, sign=PLUS, v=0):
    return p, a, x, c, b, r, sign, v


def q(p, a=0, x=0, c=0, b=0):
    return fact(p, a, x, c, b, sign=0)


CASES = {
    'location': ([fact(AT, x=X, c=RED, r=R), fact(AT, x=X, c=RED, r=S, sign=NEG)],
                 [q(AT, x=X, c=RED)]),
    'transfer': ([fact(GIVE, A, X, RED, B), fact(GIVE, B, Y, BLUE, A)],
                 [q(GIVE, x=X, c=RED), q(GIVE, x=Y, c=BLUE)]),
    'pos': ([fact(SENSE, A, v=G), fact(SENSE, B, v=H), fact(SENSE, D, v=G)],
            [q(SENSE, a) for a in (A, B, D)]),
    'same-pos': ([fact(SENSE, A, v=I), fact(SENSE, B, v=J), fact(SENSE, D, v=J)],
                 [q(SENSE, a) for a in (A, B, D)]),
    'combined': ([fact(p, a, r=r, sign=s) for p, a in ((STUDY, A), (COOK, B))
                  for r, s in ((R, PLUS), (S, NEG))], [q(STUDY, A), q(COOK, B)]),
    'comparison': ([fact(OLDER, A, b=B)], [q(OLDER, A, b=B), q(YOUNGER, B, b=A)]),
    'action/reason': ([fact(DO, A, X, v=G)], [q(p, A) for p in (ACTION, REASON, BOTH)]),
    'clue': ([fact(NOTE, A, v=H)], [q(NOTE, A)]),
    'context': ([fact(CONTEXT, B, DAY, v=I)], [q(CONTEXT, x=DAY)]),
    'missing/conflict': ([fact(AT, x=X, c=RED, r=R, sign=NEG),
                          fact(AT, x=Y, c=BLUE, r=S), fact(AT, x=Y, c=BLUE, r=S, sign=NEG)],
                         [q(AT, x=X, c=RED), q(AT, x=Y, c=BLUE)]),
}


def fixture(rows, query=False):
    # Offset zero is BOS. Each occurrence has a separate block, including
    # repeated names. A sense/gloss or context/day shares a single start.
    t = 8 * len(rows) + 3
    tokens = torch.full((1, t), 9)
    tokens[0, 0], tokens[0, -2], tokens[0, -1] = 1, 2, 0
    units = torch.zeros(1, t, 8, dtype=torch.long)
    starts = torch.zeros_like(tokens)
    links = torch.full((1, 1 if query else 7, 8), t)
    expected = torch.zeros_like(links)
    expected[0, :len(rows)] = torch.tensor(rows)
    for event, row in enumerate(rows):
        for role, unit in enumerate(row):
            if not unit:
                continue
            if unit == PLUS:
                links[0, event, role] = t + 1
                continue
            shared = (row[0], role) in ((SENSE, 7), (CONTEXT, 2), (NOTE, 7))
            offset = 1 + event * 8 + (0 if shared else role)
            starts[0, offset] = 1
            units[0, offset, role] = unit
            links[0, event, role] = offset
    return dict(tokens=tokens, unit_ids=units, starts=starts, links=links, expected=expected,
                concepts=C, plus=PLUS, query=query)


@pytest.mark.parametrize('task', CASES)
def test_full_one_hot_records(task):
    facts, queries = CASES[task]
    assert check_one_hot(**fixture(facts))
    for question in queries:
        assert check_one_hot(**fixture([question], query=True))


def test_wrong_binding_and_hidden_blank():
    batch = fixture(CASES['pos'][0])
    links = batch['links']
    links[0, 0, 7] = links[0, 1, 7]
    assert not check_one_hot(**batch)
    batch = fixture(CASES['transfer'][0])
    batch['links'][0, 6, 1] = batch['links'][0, 0, 1]
    assert not check_one_hot(**batch)
    mask = field_mask(batch['expected'])
    assert mask[:, :2].all() and mask[:, 2:, 0].all() and not mask[:, 2:, 1:].any()
    fields = batch['expected'].clone()
    fields[0, 6, 1] = A
    assert torch.equal(hard_ids(F.one_hot(fields, C)), batch['expected'])


@pytest.mark.parametrize('query', [False, True])
def test_gating_masks_hardening_and_gradients(query):
    tokens = torch.tensor([[1, 9, 8, 2, 0]])
    logits = torch.zeros(1, 1 if query else 7, 8, 7)
    logits[..., [0, 3, 4, 6]] = 1000
    logits[..., 1] = 2
    logits[..., 2] = 1
    logits.requires_grad_()
    starts = torch.tensor([[1., .49, .5, 1., 1.]], requires_grad=True)
    units = F.one_hot(torch.tensor([[D, A, B, D, D]]), C).float()
    units = units[:, :, None].expand(-1, -1, 8, -1).clone().requires_grad_()
    raw = mask_links(tokens, logits, query=query).softmax(-1)
    assert not raw[..., [0, 3, 4]].any()
    assert not raw[..., [0, 1, 2, 3, 4, 5, 7], -1].any()
    assert (raw[..., 6, -1] == int(not query)).all()
    fields, weights = route(tokens, units, starts, logits, plus=PLUS, query=query)
    assert torch.allclose(fields.sum(-1), torch.ones_like(fields[..., 0]))
    expected = raw[0, 0, 0] * torch.tensor([0., .49, .5, 0., 0., 1., 1.])
    assert torch.allclose(weights[0, 0, 0], expected / expected.sum())
    assert fields[0, 0, 0, A] == weights[0, 0, 0, 1]
    if not query:
        assert fields[0, 0, 6, PLUS] == 1
    (-fields[0, 0, 0, A].log()).backward()
    for x in (logits, units, starts):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert not logits.grad[..., [0, 3, 4, 6]].any()
    hard, links = route(tokens, units, starts, logits, plus=PLUS, query=query, hard=True)
    assert links[0, 0, 0, 2] == 1 and hard[0, 0, 0, B] == 1
    blank, _ = route(tokens, units, torch.zeros_like(starts), logits, plus=PLUS, query=query)
    assert blank.isfinite().all() and not hard_ids(blank).any()
