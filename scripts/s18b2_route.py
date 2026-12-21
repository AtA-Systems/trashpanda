"""18B2 compositional readout. No encoder, text generation or data access."""
import torch
from torch import Tensor
import torch.nn.functional as F

from .s18b_noise import canonical_ids
from .s18b_prepare import BOS, EOS
from .s18b_schema import FIELDS, PAD

POLARITY = FIELDS.index('polarity')


def field_mask(fields: Tensor) -> Tensor:
    """18B loss eligibility: even missing roles on real events require NULL."""
    mask = fields[..., :1].ne(PAD).expand_as(fields).clone()
    mask[..., 0] = True
    return mask


def mask_links(tokens: Tensor, logits: Tensor, *, query: bool) -> Tensor:
    """Shared A/B logits for link supervision, BEFORE predicted-start gating.

    Last two columns are NULL and implicit +, respectively. Non-start content
    remains in the denominator so a bad pointer incurs a link loss.
    """
    batch, length = tokens.shape
    if logits.shape != (batch, 1 if query else 7, len(FIELDS), length + 2):
        raise ValueError('expected [batch, prompts, fields, tokens + 2] links')
    content = tokens.ne(0) & tokens.ne(BOS) & tokens.ne(EOS)
    allowed = F.pad(content[:, None, :].expand(-1, len(FIELDS), -1), (0, 2))
    allowed[..., -2] = True
    allowed[:, POLARITY, -1] = not query
    return logits.masked_fill(~allowed[:, None], -torch.inf)


def route(tokens: Tensor, units: Tensor, starts: Tensor, logits: Tensor, *,
          plus: int, query: bool, hard: bool = False) -> tuple[Tensor, Tensor]:
    """Return field probabilities and effective link weights (including specials).

    units: role-specific concept probabilities [B,T,8,C]; starts: predicted
    probabilities [B,T]. logits: raw [B,7 or 1,8,T+2]. No gold input.
    Hard evaluation thresholds starts before taking the gated link argmax.
    """
    if (units.ndim != 4 or units.shape[:-1] != (*tokens.shape, len(FIELDS))
            or starts.shape != tokens.shape or not 2 <= plus < units.size(-1)):
        raise ValueError('invalid unit/start shape or positive concept ID')
    masked = mask_links(tokens, logits, query=query)
    # log-space equivalent of multiplying token probabilities by p(start)
    # then renormalizing. Avoid log(0) backward even for exact binary starts.
    keep = starts.ge(0.5) if hard else starts.gt(0)
    gate = starts.masked_fill(~keep, 1).log().masked_fill(~keep, -torch.inf)
    scores = masked + F.pad(gate, (0, 2))[:, None, None, :]
    weights = scores.softmax(-1)
    if hard:
        weights = F.one_hot(weights.argmax(-1), weights.size(-1)).to(weights)
    fields = torch.einsum('beft,btfc->befc', weights[..., :-2], units)
    specials = F.one_hot(tokens.new_tensor([PAD, plus], dtype=torch.long), units.size(-1))
    return fields + weights[..., -2:] @ specials.to(units), weights


def hard_ids(fields: Tensor) -> Tensor:
    """Use the same record erasure as the categorical codec, not a gold mask."""
    return canonical_ids(fields.argmax(-1), fields.size(-1))


@torch.no_grad()
def check_one_hot(tokens: Tensor, unit_ids: Tensor, starts: Tensor, links: Tensor,
                  expected: Tensor, *, concepts: int, plus: int, query: bool) -> bool:
    """Static pass/fail on an independently annotated batch (one side at a time).

    Integer links use token offsets, T for NULL and T+1 for implicit +.
    Require literal one-hot equality before erasure too: an absent predicate
    must not hide a stray field. This checks composition, not provenance of
    indistinguishable repeated mentions. No examples or scores are logged.
    """
    length = tokens.size(1)
    if (expected.shape != links.shape or not ((starts == 0) | (starts == 1)).all()
            or not links.eq(length).eq(expected.eq(PAD)).all()):
        return False
    units = F.one_hot(unit_ids, concepts).float()
    logits = F.one_hot(links, length + 2).float().log()
    target = F.one_hot(expected, concepts).float()
    for hard in (False, True):
        fields, _ = route(tokens, units, starts.float(), logits, plus=plus, query=query, hard=hard)
        if not torch.equal(fields, target) or not torch.equal(hard_ids(fields), expected):
            return False
    return True
