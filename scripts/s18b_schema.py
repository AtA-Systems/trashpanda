"""18B v1: 7 fact records plus one query. Each record occupies 4 x 256.

The shared encoder predicts field IDs. Only the frozen mapping between IDs and
slot payloads differs between the two primary arms. Labels never accompany a wire.
"""
import torch
from torch import nn
from torch.nn import functional as F

from trashpanda.cognition.interfaces import Slots
from .s18b_noise import canonical_ids

VERSION = '18B-v1'
FIELDS = ('predicate', 'agent', 'theme', 'color', 'recipient', 'place', 'polarity', 'value')
PAD, END = 0, 1
SEEDS = (18001, 18002, 18003)
BOUND = 128


def records(facts, query):
    """No truncation, implicit query answering or arbitrary content in padding."""
    if not 1 <= len(facts) <= 7:
        raise ValueError('expected one to seven facts')
    for event in (*facts, query):
        if len(event) != len(FIELDS) or not event[0] or not all(type(x) is str for x in event):
            raise ValueError('invalid event')
    return (*facts, *(('',) * 8 for _ in range(7 - len(facts))), query)


def training_codebook(fields, answers, concepts):
    """Estimate a regularized conditional context distribution per training concept.

    Use within-record co-occurrences, never passage/answer cross-products. Clean
    answer sequences are records too. A self-count ensures full rank. The rows
    form a fixed continuous codebook, not an end-to-end trainable embedding.
    """
    if not 3 <= concepts <= BOUND or fields.shape[-2:] != (8, 8) or answers.shape[-1] != 5:
        raise ValueError('wrong codebook dimensions')
    counts = torch.eye(concepts, dtype=torch.float64)
    for events in (fields.reshape(-1, 8), answers.reshape(-1, 5)):
        for chunk in events.split(4096):
            histogram = counts.new_zeros((len(chunk), concepts))
            histogram.scatter_add_(1, chunk.long(), counts.new_ones(chunk.shape))
            histogram[:, :2] = 0
            counts.addmm_(histogram.T, histogram)
    if (counts.diag()[2:] == 1).any():
        raise ValueError('concept without training support')
    # Scale frequent concepts down, normalize all nonempty payloads to unit length.
    freq = counts.diag().sqrt()
    vectors = F.normalize(counts / freq, dim=1).float()
    vectors[PAD].zero_()
    return F.pad(vectors, (0, BOUND - concepts))


class Codec(nn.Module):
    def __init__(self, concepts, learned=None):
        super().__init__()
        if not 3 <= concepts <= BOUND:
            raise ValueError('concept inventory exceeds a half slot')
        if learned is None:
            table = torch.eye(concepts, BOUND)
            table[PAD].zero_()
        else:
            table = learned.detach().clone()
        if (table.shape != (concepts, BOUND) or not torch.isfinite(table).all()
                or table[0].any() or not torch.allclose(table[1:].norm(dim=1), table.new_ones(concepts - 1))):
            raise ValueError('malformed concept table')
        self.register_buffer('table', table)
        if not torch.equal(self.lookup(table), torch.arange(concepts, device=table.device)):
            raise ValueError('indistinguishable concept codes')

    def lookup(self, values):
        return (values @ self.table.T).argmax(-1).masked_fill(~values.any(dim=-1), PAD)

    def events(self, ids):
        if ids.shape[1:] != (8, 8):
            raise ValueError('expected [batch, 8 records, 8 fields]')
        # A missing predicate erases the entire record, including any stray fields.
        ids = canonical_ids(ids, len(self.table))
        valid = ids[:, :, 0].gt(END).repeat_interleave(4, dim=1)
        x = F.embedding(ids, self.table).reshape(len(ids), 32, 256)
        return Slots(x.masked_fill(~valid.unsqueeze(-1), 0), valid)

    def unpack_events(self, wire):
        x = wire.checked(32, 256, device=self.table.device, required=False).values
        return self.lookup(x.reshape(len(x), 8, 8, BOUND))

    def answers(self, ids):
        """Pack up to four predicted units. Invalid sequences produce a blank wire.

        Ignore everything after the first EOS; even predicted length must come
        from the core. Blank wires must count as errors regardless of decoder text.
        """
        if ids.shape[1:] != (5,):
            raise ValueError('expected four answer units and a terminator')
        ids = canonical_ids(ids, len(self.table))[:, :4]
        valid = ids.gt(END)
        x = F.embedding(ids.masked_fill(~valid, PAD), self.table)
        return Slots(F.pad(x, (0, 128, 0, 28)), F.pad(valid, (0, 28)))

    def unpack_answers(self, wire):
        x = wire.checked(32, 256, device=self.table.device, required=False)
        labels = F.pad(self.lookup(x.values[:, :4, :128]), (0, 1))
        length = x.valid[:, :4].sum(dim=1, keepdim=True)
        return labels.scatter(1, length, END).masked_fill(length.eq(0), PAD)


def check_capacity(codec):
    """Geometry stress check, not a claim of understanding future 18D concepts."""
    device = codec.table.device
    ids = torch.arange(64, device=device).reshape(1, 8, 8) % (len(codec.table) - 2) + 2
    answers = torch.cat([ids[:, 0, :4], ids.new_full((1, 1), END)], dim=1)
    x, y = codec.events(ids), codec.answers(answers)
    if (not x.valid.all() or not torch.equal(codec.unpack_events(x), ids)
            or not torch.equal(codec.unpack_answers(y), answers)):
        raise ValueError('saturated wire failed round trip')
