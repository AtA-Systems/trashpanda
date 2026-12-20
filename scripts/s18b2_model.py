"""18B2 paired readers. The runner controls global FP32/determinism settings."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .s18b_model import _block, _padding, _reader
from .s18b_prepare import BOS, EOS
from .s18b2_route import field_mask, mask_links, route


class Encoder(nn.Module):
    """Initialize on CPU, then move to the training device. No partner inputs."""

    def __init__(self, composed: bool, seed: int, vocab=768, concepts=118, plus=2):
        super().__init__()
        self.plus = plus
        # Only seed the CPU generator. Allocate the arm-specific head last so
        # every common parameter is paired without disturbing the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.token = nn.Embedding(vocab, 96, padding_idx=0)
            self.position = nn.Embedding(160, 96)
            self.blocks = nn.ModuleList([_block(96) for _ in range(2)])
            self.start = nn.Linear(96, 1)
            self.unit = nn.Linear(96, 8 * concepts)
            self.prompts = nn.Embedding(8 * 8, 96)
            self.read = _reader(96)
            self.key = nn.Linear(96, 96, bias=False)
            self.pointer = nn.Linear(96, 96)
            self.special = nn.Linear(96, 2)
            self.direct = None if composed else nn.Linear(96, concepts)

    def forward(self, tokens: Tensor, query: bool, hard=False) -> dict[str, Tensor]:
        batch, length = tokens.shape
        if not 1 <= length <= 160:
            raise ValueError('Expected 1..160 text tokens')
        pad = _padding(tokens.ne(0))
        x = self.token(tokens) + self.position.weight[:length]
        prompts = self.prompts.weight[-8:] if query else self.prompts.weight[:-8]
        with sdpa_kernel(SDPBackend.MATH):
            for block in self.blocks:
                x = block(x, src_key_padding_mask=pad)
            read = self.read(prompts.expand(batch, -1, -1), x, memory_key_padding_mask=pad)

        start_logits = self.start(x).squeeze(-1)
        starts = start_logits.sigmoid()
        unit_logits = self.unit(x).unflatten(-1, (8, -1))
        units = unit_logits.softmax(-1)
        # Each event has eight role prompts. Its predicate pointer (role 0)
        # localizes the event anchor, including NULL for absent events.
        scores = self.pointer(read) @ self.key(x).transpose(1, 2) / (96 ** 0.5)
        logits = torch.cat((scores, self.special(read)), -1).unflatten(1, (-1, 8))
        fields, links = route(tokens, units, starts, logits, plus=self.plus, query=query, hard=hard)
        if self.direct is not None:
            fields = self.direct(read).unflatten(1, (-1, 8)).softmax(-1)
        return dict(fields=fields, links=links, starts=starts, units=units,
                    start_logits=start_logits, unit_logits=unit_logits, link_logits=logits)


def _target(values: Tensor, ids: Tensor) -> Tensor:
    return values.gather(-1, ids.long().unsqueeze(-1)).squeeze(-1)


def loss(out, tokens, unit_ids, starts, links, fields, query):
    """One side's loss; average passage and question scalars with equal weight."""
    content = tokens.ne(0) & tokens.ne(BOS) & tokens.ne(EOS)
    span = F.binary_cross_entropy_with_logits(out['start_logits'], starts.float(), reduction='none')
    units = -_target(out['unit_logits'].log_softmax(-1), unit_ids)
    # One boundary and eight role-specific labels per eligible token, including
    # inactive roles. Neither long sequences nor sparse events change weights.
    unit_loss = ((span + units.sum(-1)) * content).sum() / (9 * content.sum().clamp_min(1))

    valid = field_mask(fields)
    count = valid.sum().clamp_min(1)
    # Supervise before start gating: even non-start tokens compete for mass.
    logits = mask_links(tokens, out['link_logits'], query=query)
    link_nll = -_target(logits.log_softmax(-1), links)
    link_loss = link_nll.masked_fill(~valid, 0).sum() / count
    probability = _target(out['fields'], fields)
    field_loss = -probability.masked_fill(~valid, 1).clamp_min(torch.finfo(probability.dtype).tiny).log().sum() / count
    return 0.5 * unit_loss + 0.5 * link_loss + field_loss
