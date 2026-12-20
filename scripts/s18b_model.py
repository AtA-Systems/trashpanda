"""Independent 18B neural modules. Packing and hard decisions live outside the nets."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from trashpanda.cognition.interfaces import Slots


def _block(width: int) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        width, 4, 2 * width, dropout=0, activation='gelu', batch_first=True,
    )


def _reader(width: int) -> nn.TransformerDecoderLayer:
    return nn.TransformerDecoderLayer(
        width, 4, 2 * width, dropout=0, activation='gelu', batch_first=True,
    )


def _padding(valid: Tensor) -> Tensor:
    # On a blank row attend to one zeroed placeholder, never an all-masked softmax.
    pad = ~valid
    pad[:, 0] &= valid.any(dim=1)
    return pad


class Encoder(nn.Module):
    """Read one text at a time, with separate readout prompts for the query."""

    def __init__(self, vocab: int, concepts: int):
        super().__init__()
        self.token = nn.Embedding(vocab, 96, padding_idx=0)
        self.position = nn.Embedding(160, 96)
        self.blocks = nn.ModuleList([_block(96) for _ in range(2)])
        self.prompts = nn.Embedding(8 * 8, 96)
        self.read = _reader(96)
        self.output = nn.Linear(96, concepts)

    def forward(self, tokens: Tensor, question: bool) -> Tensor:
        batch, length = tokens.shape
        if not 1 <= length <= 160:
            raise ValueError('Expected 1..160 text tokens')
        pad = _padding(tokens.ne(0))
        x = self.token(tokens) + self.position.weight[:length]
        for block in self.blocks:
            x = block(x, src_key_padding_mask=pad)
        prompts = self.prompts.weight[-8:] if question else self.prompts.weight[:-8]
        fields = self.read(prompts.expand(batch, -1, -1), x, memory_key_padding_mask=pad)
        return self.output(fields).unflatten(1, (-1, 8))


class Core(nn.Module):
    """A set of ordered-role records, one distinguished query and five output prompts."""

    def __init__(self, concepts: int, equality: bool = False):
        super().__init__()
        self.record = nn.Linear(8 * 128, 96, bias=False)
        self.match = nn.Linear(8 * 8, 96, bias=False) if equality else None
        self.norm = nn.LayerNorm(96)
        self.kind = nn.Embedding(2, 96)
        self.answers = nn.Embedding(5, 96)
        self.blocks = nn.ModuleList([_block(96) for _ in range(2)])
        self.output = nn.Linear(96, concepts)

    def forward(self, wire: Slots) -> Tensor:
        batch = wire.values.size(0)
        values = wire.values.masked_fill(~wire.valid.unsqueeze(-1), 0)
        fields = values.reshape(batch, 8, 8, 128)
        records = self.record(fields.flatten(2))
        if self.match is not None:
            # All role pairs against the query. Zero (empty) never matches zero.
            matches = fields @ fields[:, -1:].transpose(-1, -2)
            records = records + self.match(matches.flatten(2))
        kinds = torch.cat((self.kind.weight[:1].expand(7, -1), self.kind.weight[1:]))
        records = self.norm(records) + kinds
        x = torch.cat((records, self.answers.weight.expand(batch, -1, -1)), dim=1)
        valid = wire.valid.reshape(batch, 8, 4).any(-1)
        # Output prompts are always visible, even if the predicted query is blank.
        pad = nn.functional.pad(~valid, (0, 5), value=False)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=pad)
        return self.output(x[:, -5:])


class Decoder(nn.Module):
    """Causal text generation from up to four ordered answer units only."""

    def __init__(self, vocab: int):
        super().__init__()
        self.unit = nn.Sequential(nn.Linear(128, 64, bias=False), nn.LayerNorm(64))
        self.order = nn.Embedding(4, 64)
        self.token = nn.Embedding(vocab, 64, padding_idx=0)
        self.position = nn.Embedding(32, 64)
        self.read = _reader(64)
        self.output = nn.Linear(64, vocab)
        self.register_buffer('causal', torch.ones(32, 32, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, wire: Slots, prefix: Tensor) -> Tensor:
        length = prefix.size(1)
        if not 1 <= length <= 32:
            raise ValueError('Expected 1..32 prefix tokens')
        valid = wire.valid[:, :4]
        units = wire.values[:, :4, :128].masked_fill(~valid.unsqueeze(-1), 0)
        memory = self.unit(units) + self.order.weight
        x = self.token(prefix) + self.position.weight[:length]
        x = self.read(x, memory, tgt_mask=self.causal[:length, :length],
                      memory_key_padding_mask=_padding(valid))
        return self.output(x)

    @torch.no_grad()
    def decode(self, wire: Slots, bos: int, eos: int, limit: int = 32) -> Tensor:
        if not 0 <= limit <= 32:
            raise ValueError('Expected decode limit in 0..32')
        prefix = torch.full((len(wire.valid), 1), bos, dtype=torch.long, device=wire.valid.device)
        done = torch.zeros_like(prefix[:, 0], dtype=torch.bool)
        for _ in range(limit):
            token = self(wire, prefix)[:, -1].argmax(-1).masked_fill(done, 0)
            prefix = torch.cat((prefix, token[:, None]), dim=1)
            done |= token.eq(eos)
            if done.all():
                break
        return prefix[:, 1:]
