"""18B text-to-text control and restricted 18A predictors. IDs are right-padded with 0."""

import torch
from torch import nn


class _TextControl(nn.Module):
    """Shared source Transformer; field predictions never feed the text decoder."""

    def __init__(self, vocab: int, concepts: int, width: int, expansion: int):
        super().__init__()
        self.token = nn.Embedding(vocab, width, padding_idx=0)
        self.source_pos = nn.Embedding(160, width)
        self.target_pos = nn.Embedding(32, width)
        self.language = nn.Embedding(2, width)
        self.source_type = nn.Embedding(2, width)
        self.events = nn.Embedding(8, width)
        config = dict(d_model=width, nhead=4, dim_feedforward=expansion * width,
                      batch_first=True, activation='gelu', dropout=0.0)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**config), 2,
                                             enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**config), 2)
        for stack in (self.encoder, self.decoder):
            for p in stack.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.fields = nn.Linear(width, 8 * concepts)
        self.output = nn.Linear(width, vocab)

    def _encode(self, ids, query):
        # Learned readout slots also keep attention defined for empty sources.
        slots = self.events.weight[7:] if query else self.events.weight[:7]
        tokens = self.token(ids) + self.source_pos.weight[:ids.size(1)]
        x = torch.cat((slots.expand(ids.size(0), -1, -1), tokens), dim=1)
        mask = nn.functional.pad(ids.eq(0), (slots.size(0), 0), value=False)
        encoded = self.encoder(x + self.source_type.weight[int(query)], src_key_padding_mask=mask)
        return encoded, mask

    def _sources(self, passage, question):
        p, pm = self._encode(passage, False)
        q, qm = self._encode(question, True)
        return (torch.cat((p, q), 1), torch.cat((pm, qm), 1)), torch.cat((p[:, :7], q[:, :1]), 1)

    def _generate(self, sources, prefix, output_language):
        memory, padding = sources
        n = prefix.size(1)
        x = self.token(prefix) + self.target_pos.weight[:n] + self.language(output_language)[:, None]
        causal = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        hidden = self.decoder(x, memory, tgt_mask=causal, memory_key_padding_mask=padding)
        return self.output(hidden)

    def forward(self, passage, question, prefix, output_language):
        sources, slots = self._sources(passage, question)
        return self._generate(sources, prefix, output_language), self.fields(slots).unflatten(-1, (8, -1))

    @torch.no_grad()
    def decode(self, passage, question, output_language, bos: int, eos: int, limit: int = 32):
        """Greedy, excluding BOS; retain real EOS, zero subsequent positions, never force EOS."""
        if not 0 <= limit <= 32:
            raise ValueError('limit must be between 0 and 32')
        sources, _ = self._sources(passage, question)
        prefix = passage.new_full((passage.size(0), 1), bos)
        done = torch.zeros_like(output_language, dtype=torch.bool)
        for _ in range(limit):
            logits = self._generate(sources, prefix, output_language)[:, -1]
            token = logits.argmax(-1).masked_fill(done, 0)
            prefix = torch.cat((prefix, token[:, None]), 1)
            done |= token.eq(eos)
            if done.all():
                break
        return prefix[:, 1:]


def _count(model):
    return sum(p.numel() for p in model.parameters())


def make_control(vocab: int, concepts: int, target: int) -> nn.Module:
    """Prefer 4x FFNs; binary search actual, monotone counts at four-head widths 4..512."""
    if min(vocab, concepts, target) <= 0:
        raise ValueError('vocab, concepts and target must be positive')
    for expansion in (4, 3, 5, 2, 6):
        lo, hi = 1, 128
        best = None
        # Meta candidates consume neither parameter storage nor training RNG draws.
        with torch.device('meta'):
            while lo <= hi:
                mid = (lo + hi) // 2
                width = 4 * mid
                size = _count(_TextControl(vocab, concepts, width, expansion))
                candidate = (abs(size - target), width)
                if best is None or candidate < best:
                    best = candidate
                if size < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
        if 20 * best[0] <= target:
            model = _TextControl(vocab, concepts, best[1], expansion)
            if 20 * abs(_count(model) - target) <= target:
                return model
    raise ValueError(f'no text control within 5% of {target} parameters')


class Shortcut(nn.Module):
    """Predict five concept slots (including termination) without answer history.

    question: ordered question only. bag: same question plus exact passage token
    counts (no order or padding). position: only the two 160-position occupancy
    masks, i.e. length/frame cues for right-padded inputs, no lexical identities.
    """

    def __init__(self, vocab: int, concepts: int, mode: str):
        super().__init__()
        if mode not in ('question', 'bag', 'position'):
            raise ValueError(f'unknown shortcut: {mode}')
        self.mode = mode
        if mode == 'position':
            features = 320
        else:
            self.token = nn.Embedding(vocab, 64, padding_idx=0)
            self.encoder = nn.GRU(64, 64, batch_first=True)
            features = 64 + (vocab if mode == 'bag' else 0)
        self.head = nn.Sequential(nn.Linear(features, 128), nn.GELU(), nn.Linear(128, 5 * concepts))

    def forward(self, passage, question):
        if self.mode == 'position':
            masks = [nn.functional.pad(x.ne(0), (0, 160 - x.size(1))) for x in (passage, question)]
            features = torch.cat(masks, 1).to(self.head[0].weight.dtype)
        else:
            states, _ = self.encoder(self.token(question))
            lengths = question.ne(0).sum(1)
            states = nn.functional.pad(states, (0, 0, 1, 0))
            features = states[torch.arange(len(question), device=question.device), lengths]
            if self.mode == 'bag':
                counts = passage.new_zeros((len(passage), self.token.num_embeddings))
                counts.scatter_add_(1, passage, passage.ne(0).long())
                features = torch.cat((features, counts.to(features.dtype)), 1)
        return self.head(features).unflatten(-1, (5, -1))
