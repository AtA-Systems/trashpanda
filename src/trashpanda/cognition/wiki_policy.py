"""Single-question CPU adapter for the frozen Wikipedia pair representation."""

import itertools
import math
import re
from pathlib import Path
from typing import Protocol

import torch
from tokenizers import Tokenizer
from torch import nn

from trashpanda import checkpoint as cp
from trashpanda.cognition.wiki_core import WikiCore


class Passage(Protocol):
    @property
    def title(self) -> str: ...

    @property
    def text(self) -> str: ...


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def features(q, title, body, rank, score, top):
    """Frozen 021 feature order; kept independent of the preparation scripts."""
    a, t, b = set(q), set(title), set(body)
    overlap = a & b
    pairs = set(itertools.pairwise(q))
    denom = max(1, len(a))
    local = rank is None
    return [
        len(overlap) / denom,
        len(a & t) / denom,
        len(a & t) / max(1, len(t)),
        len(overlap) / max(1, len(b)),
        len(overlap) / max(1, len(a | b)),
        len(pairs.intersection(itertools.pairwise(body))) / max(1, len(pairs)),
        len(q) / 40,
        len(title) / 24,
        len(body) / 210,
        float(bool(a & t)),
        float(any(w.isnumeric() for w in body)),
        float(any(w.isnumeric() for w in overlap)),
        float(local),
        0 if local else 1 / (rank + 1),
        0 if local else score / max(top, 1e-9),
        0 if local else math.log1p(score) / 8,
    ]


class CorePolicy:
    """Return a slot in caller order, or the actual candidate count for action."""

    def __init__(self, model: nn.Module, tokenizer: Tokenizer):
        torch.set_num_threads(1)
        self.model = model.cpu().eval()
        self.tokenizer = tokenizer

    def _encode(self, text, limit):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) > limit:
            raise ValueError(f"input exceeds the {limit}-token limit")
        return ids

    @torch.inference_mode()
    def __call__(
        self, question: str, candidates: list[tuple[Passage, float]], local: bool
    ) -> int:
        k = 1 if local else 5
        n = len(candidates)
        if n > k:
            raise ValueError("too many candidates")
        if not n:
            return 0
        ids = torch.zeros((1, k, 256), dtype=torch.int32)
        types = torch.zeros_like(ids)
        x = torch.zeros((1, k, 16), dtype=torch.float32)
        query = [101, *self._encode(question, 40), 102]
        q = words(question)
        order = sorted(range(n), key=lambda i: -candidates[i][1])
        top = candidates[order[0]][1]
        for rank, slot in enumerate(order):
            passage, score = candidates[slot]
            doc = [
                *self._encode(passage.title, 24),
                102,
                *self._encode(passage.text, 188),
                102,
            ]
            ids[0, slot, : len(query) + len(doc)] = torch.tensor(query + doc)
            types[0, slot, len(query) :] = 1
            x[0, slot] = torch.tensor(
                features(
                    q,
                    words(passage.title),
                    words(passage.text),
                    None if local else rank,
                    score,
                    top,
                ),
                dtype=x.dtype,
            )
        logits = self.model(ids, types, x)[0]
        valid = torch.cat((logits[:n], logits[k : k + 1]))
        if not torch.isfinite(valid).all():
            raise FloatingPointError("invalid policy logits")
        return int(valid.argmax())


def load_core(checkpoint: Path, ranker_dir: Path) -> CorePolicy:
    torch.set_num_threads(1)
    model = WikiCore()
    cp.load_checkpoint(checkpoint, model=model)
    return CorePolicy(model, Tokenizer.from_file(str(ranker_dir / "tokenizer.json")))
