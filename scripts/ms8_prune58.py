"""Cumulative physical FP32 scalar pruning for MS8 experiment 59."""

import hashlib

import torch

_SUFFIXES = tuple(f".mlp.{proj}_proj.weight" for proj in ("gate", "up", "down"))


def _lowest(scores, limit, ids=None):
    """Select positions, breaking a split boundary tie by global index."""
    k = min(limit, scores.numel())
    if k == scores.numel():
        return torch.arange(k, device=scores.device)
    values, pos = scores.topk(k + 1, largest=False, sorted=False)
    # Discard one maximum. If there are two, topk may have omitted earlier ties.
    boundary = values.max()
    below = pos[values < boundary]
    if below.numel() == k:
        return below
    # Masked zeros never need tie resolution, even when almost fully pruned.
    if boundary == torch.inf:
        return below
    ties = (scores == boundary).nonzero().flatten()
    needed = k - below.numel()
    if ids is None:  # Local positions are already in global index order.
        chosen = ties[:needed]
    else:
        chosen = ties[ids[ties].topk(needed, largest=False, sorted=False).indices]
    return torch.cat((below, chosen))


class Pruner:
    def __init__(self, model):
        self.model = model
        self.weights = {}
        self.size = 0
        for name, w in model.named_parameters():
            if not name.endswith(_SUFFIXES):
                continue
            if w.dtype != torch.float32 or w.ndim != 2:
                raise ValueError(f"expected FP32 matrix: {name}")
            self.weights[name] = w
            self.size += w.numel()

    def layout(self):
        return [[name, w.numel()] for name, w in self.weights.items()]

    @torch.no_grad()
    def rank(self, activity, limit):
        """Return live global IDs in (FP32 score, global ID) order."""
        if type(limit) is not int or limit < 0:
            raise ValueError("expected nonnegative integer limit")
        if not limit or not self.size:
            return torch.empty(0, dtype=torch.int64, device="cpu")
        device = next(iter(self.weights.values())).device
        best = torch.empty(0, dtype=torch.float32, device=device)
        ids = torch.empty(0, dtype=torch.int64, device=device)
        offset = 0
        for name, w in self.weights.items():
            rms = activity[name]
            if (
                rms.device.type != "cpu"
                or rms.dtype != torch.float32
                or rms.shape != (w.shape[1],)
                or not torch.isfinite(rms).all()
                or (rms < 0).any()
            ):
                raise ValueError(f"invalid input RMS: {name}")
            scores = w.abs().mul_(rms.to(w.device)).flatten()
            if scores.numel() and not torch.isfinite(scores.max()):
                raise ValueError(f"nonfinite score: {name}")
            scores.masked_fill_(w.flatten() == 0, torch.inf)
            pos = _lowest(scores, limit)
            pos = pos[scores[pos] != torch.inf]
            best = torch.cat((best, scores[pos].to(device)))
            ids = torch.cat((ids, (pos + offset).to(device)))
            keep = _lowest(best, limit, ids)
            best, ids = best[keep], ids[keep]
            offset += w.numel()
            del scores
        order = ids.argsort()
        return ids[order[best[order].argsort(stable=True)]].cpu()

    def _groups(self, ids):
        """Map each matrix to (positions in caller order, row, column)."""
        if (
            not isinstance(ids, torch.Tensor)
            or ids.dtype != torch.int64
            or ids.ndim != 1
        ):
            raise ValueError("expected int64 ID vector")
        ordered, order = ids.cpu().sort()
        if ordered.numel() and (ordered[0] < 0 or ordered[-1] >= self.size):
            raise ValueError("ID out of range")
        if (ordered[1:] == ordered[:-1]).any():
            raise ValueError("duplicate ID")
        groups = {}
        start = offset = 0
        for name, w in self.weights.items():
            end = int(torch.searchsorted(ordered, offset + w.numel()))
            if end > start:
                local = ordered[start:end] - offset
                groups[name] = order[start:end], local // w.shape[1], local % w.shape[1]
            offset += w.numel()
            start = end
        return groups

    @torch.no_grad()
    def zero(self, ids):
        groups = self._groups(ids)
        old = torch.empty(ids.numel(), dtype=torch.float32, device="cpu")
        for name, (pos, row, col) in groups.items():
            old[pos] = self.weights[name][row, col].cpu()
        if (old == 0).any():
            raise ValueError("already zero")
        for name, (_, row, col) in groups.items():
            self.weights[name][row, col] = 0.0
        return old

    def _checked(self, ids, old):
        groups = self._groups(ids)
        if (
            not isinstance(old, torch.Tensor)
            or old.dtype != torch.float32
            or old.device.type != "cpu"
            or old.shape != ids.shape
            or (old == 0).any()
        ):
            raise ValueError("invalid old values")
        for name, (_, row, col) in groups.items():
            if self.weights[name][row, col].view(torch.int32).any():
                raise ValueError("expected physical zero")
        return groups

    @torch.no_grad()
    def restore(self, ids, old):
        for name, (pos, row, col) in self._checked(ids, old).items():
            w = self.weights[name]
            w[row, col] = old[pos].to(w.device)

    @torch.no_grad()
    def audit(self, ids, old):
        """Hash all parameters in pilot order with the supplied edits undone in scratch."""
        groups = self._checked(ids, old)
        digest = hashlib.sha256()
        for name, w in self.model.named_parameters():
            cpu = w.detach().to("cpu", copy=True)
            if name in groups:
                pos, row, col = groups.pop(name)
                cpu[row, col] = old[pos]
            digest.update(name.encode())
            digest.update(
                memoryview(cpu.contiguous().reshape(-1).view(torch.uint8).numpy())
            )
            del cpu
        if groups:
            raise ValueError("missing projection")
        return digest.hexdigest()
