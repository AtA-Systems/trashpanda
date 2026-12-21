"""18Z rate and monitor checks. The worker sets deterministic FP32 globally."""
import math
from statistics import fmean

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .s18b_noise import canonical_ids
from .s18b2_route import field_mask
from .s18z_graph import predict


_BATCH = 64
_INPUTS = ('tokens', 'unit_ids', 'starts', 'links', 'fields')


def _facts(ids, shifts):
    # Eight 7-bit IDs per fact: no collisions, and sorting preserves multiplicity.
    return (ids << shifts).sum(-1).sort(1).values


def _side(model, batch, query, shifts):
    gold = batch[-1]
    logits = predict(model, batch[0], query)
    ids = canonical_ids(logits.argmax(-1), logits.size(-1))
    if query:
        exact = ids.eq(gold).flatten(1).all(1)
    else:
        exact = _facts(ids, shifts).eq(_facts(gold, shifts)).all(1)
    mask = field_mask(gold)
    nll = -logits.log_softmax(-1).gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    member = nll.masked_fill(~mask, 0).sum((1, 2)) / mask.sum((1, 2))
    return exact.view(-1, 2).all(1), member.view(-1, 2).mean(1)


@torch.inference_mode()
def validate(model, panel):
    """Score adjacent bag pairs. Only unfamiliar wording contributes to selection."""
    keys, data = panel['keys'], panel['data']
    n = 2 * len(keys)
    if not n or any(kind != 'bag' for _, _, _, kind in keys):
        raise ValueError('expected rate or monitor bag pairs')
    inputs = tuple(tuple(data[f'{side}_{name}'] for name in _INPUTS) for side in 'pq')
    if any(len(t) != n for side in inputs for t in side):
        raise ValueError('expected two members per key')
    device = inputs[0][0].device
    shifts = torch.arange(8, device=device) * 7
    results = []
    training = model.training
    model.eval()
    try:
        with sdpa_kernel(SDPBackend.MATH), torch.autocast(device.type, enabled=False):
            for start in range(0, n, _BATCH):
                batch = tuple(tuple(t[start:start + _BATCH] for t in side) for side in inputs)
                loss = model(batch)
                p, pn = _side(model, batch[0], False, shifts)
                q, qn = _side(model, batch[1], True, shifts)
                results.append(torch.stack((p, p & q, (pn + qn) * .5, loss.expand_as(p)), 1))
    finally:
        model.train(training)

    # One host transfer. Average pairs within task, then tasks within stratum.
    rows = torch.cat(results).cpu().double()
    groups = {}
    for i, (task, _, label, _) in enumerate(keys):
        groups.setdefault(label, {}).setdefault(task, []).append(i)
    cells = {label: torch.stack([rows[ix, :3].mean(0) for ix in tasks.values()])
             for label, tasks in groups.items()}
    strata = {label: float(value[:, 0].mean()) for label, value in cells.items()}
    # Average all task × edge cells together so equal hit counts tie exactly.
    score, joint, nll = torch.cat([v for k, v in cells.items() if k.startswith('U')]).mean(0).tolist()
    familiar = float(torch.cat([v for k, v in cells.items() if k.startswith('F')])[:, 0].mean())
    return dict(score=score, nll=nll, joint=joint, loss=float(rows[:, 3].mean()),
                familiar=familiar, strata=strata)


class Stopper:
    """Independent raw checkpoint and smoothed patience state, saved via vars()."""
    def __init__(self):
        self.best_step = self.best_score = self.best_nll = None
        self.reference = None
        self.stale = self.halvings = self.last_step = 0
        self.recent = []

    def update(self, step: int, score: float, nll: float) -> dict:
        if not math.isfinite(score) or not math.isfinite(nll):
            raise ValueError('nonfinite monitor check')
        if (step <= 0 or step % 1000 or step > 60000 or self.stale == 5
                or (self.last_step and step != self.last_step + 1000)
                or (not self.last_step and step > 13000)):
            raise ValueError('expected consecutive 1k checks including 13k–15k')
        self.last_step = step
        self.recent = (self.recent + [score])[-3:]
        best = halve = False
        stop = None
        if step >= 15000:
            if self.best_step is None or (score, -nll) > (self.best_score, -self.best_nll):
                best = True
                self.best_step, self.best_score, self.best_nll = step, score, nll
            smooth = fmean(self.recent)
            # Allow roundoff at the inclusive 1.5 percentage point boundary.
            if self.reference is None or smooth - self.reference >= .015 - 1e-15:
                self.reference = smooth
                self.stale = 0
            else:
                self.stale += 1
                if self.stale == 5:
                    if self.halvings == 2:
                        stop = 'plateau'
                    else:
                        self.halvings += 1
                        self.stale = 0
                        halve = True
        if step == 60000 and not stop:
            stop = 'step-censored'
        return dict(best=best, halve=halve, stop=stop)


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    return math.isfinite(value)


def choose(rows):
    """Rank only complete, finite EN/ES × 3k/4k/5k checks for one shape."""
    # Rate scores are multiples of 1/160; discard binary summation noise on ties.
    ranks = [(-round(math.fsum(r['score'] for r in checks), 14), math.fsum(r['nll'] for r in checks), peak)
             for peak, checks in rows.items()
             if len(checks) == 6 and all(_finite(r) for r in checks)]
    if not ranks:
        raise ValueError('no eligible rate')
    return min(ranks)[2]
