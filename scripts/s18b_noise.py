"""Train-only 18B out-of-fold noise channels, without fitting or calling partners.

The caller supplies the full training manifest in row order (groups may repeat),
raw aligned partner outputs and actual partner training sets. Set checks cannot
attest to the provenance of predictions, or detect a group omitted from both
manifest and declarations. Never supply validation/test rows to fit_noise.
"""
import hashlib

import torch


def fold(group: str) -> int:
    """Stable three-way split of exact, nonblank UTF-8 group identifiers."""
    if not isinstance(group, str) or not group.strip():
        raise ValueError('expected a nonblank group identifier')
    return int.from_bytes(hashlib.sha256(group.encode('utf-8')).digest(), 'big') % 3


def _check_split(groups, trained_groups, n):
    if not isinstance(groups, list) or len(groups) != n:
        raise ValueError('provide one training group per row')
    held = [set() for _ in range(3)]
    for group in groups:
        held[fold(group)].add(group)
    if not all(held):
        raise ValueError('all three held-out folds must be nonempty')
    if (not isinstance(trained_groups, dict) or set(trained_groups) != {0, 1, 2}
            or any(type(k) is not int for k in trained_groups)):
        raise ValueError('expected training sets for exactly folds 0, 1, 2')
    universe = set(groups)
    for k, excluded in enumerate(held):
        actual = trained_groups[k]
        if not isinstance(actual, set) or actual != universe - excluded:
            raise ValueError(f'partner {k} must train on exactly the complementary groups')


def _ids(x):
    if (not isinstance(x, torch.Tensor) or x.dtype != torch.long
            or x.shape[1:] not in ((8, 8), (5,))):
        raise ValueError('expected int64 [N,8,8] events or [N,5] answers')
    return x.cpu()


def canonical_ids(x, concepts):
    if x.ndim == 3:
        fields = x.masked_fill((x < 2) | (x >= concepts), 0)
        return fields.masked_fill(fields[:, :, :1].eq(0), 0)
    # Only the prefix through the first predicted EOS is meaningful. Never
    # consult the target EOS, salvage a malformed prefix or force termination.
    eos = x.eq(1)
    after = eos.cumsum(1) > eos.long()
    prefix = x.masked_fill(after, 0)
    bad = (~eos.any(1) | eos[:, 0] | (((x <= 0) | (x >= concepts)) & ~after).any(1))
    return prefix.masked_fill(bad[:, None], 0)


def _clean(x, concepts):
    if not torch.equal(x, canonical_ids(x, concepts)) or (x.ndim == 2 and x[:, 0].eq(0).any()):
        raise ValueError('invalid clean IDs, EOS or padding')


def fit_noise(gold: torch.LongTensor, predictions: torch.LongTensor, groups: list[str],
              trained_groups: dict[int, set[str]], concepts: int) -> dict[str, torch.Tensor]:
    """Count OOF outputs by flattened position and gold ID, including PAD/EOS.

    Return CPU int64 counts[field, source, output]. For each row, predictions
    must come from partner fold(groups[row]); trained_groups is keyed by the
    fold *excluded*. Event IDs outside [2, concepts) erase to zero; a missing
    predicate erases its entire record (facts and query alike). Answers
    require 1..4 content IDs then EOS=1; ignore logits' IDs after predicted EOS,
    erase the entire answer on malformed prefix or missing EOS. Gold must be
    canonical (zero padding after EOS). No schema-specific roles are inferred.
    """
    if type(concepts) is not int or concepts < 3:
        raise ValueError('concepts must include PAD, EOS and content')
    gold, predictions = _ids(gold), _ids(predictions)
    if predictions.shape != gold.shape:
        raise ValueError('prediction coverage must match gold exactly')
    _check_split(groups, trained_groups, len(gold))
    _clean(gold, concepts)
    source = gold.flatten(1)
    output = canonical_ids(predictions, concepts).flatten(1)
    fields = source.size(1)
    index = (torch.arange(fields) * concepts + source) * concepts + output
    counts = torch.bincount(index.flatten(), minlength=fields * concepts * concepts)
    return {'counts': counts.view(fields, concepts, concepts)}


def corrupt(clean: torch.LongTensor, noise: dict, seed: int) -> torch.LongTensor:
    """Draw CPU IDs independently per field, erasing unseen source/field pairs.

    Reuse seed, shape and row order for matched controls: one uniform per slot,
    even padding or deterministic slots. No clean length mask: sampled answers
    stop at sampled EOS or erase to all zeros if invalid. Marginals cannot
    reproduce joint partner errors; recombining slots can create extra invalid
    answers or inconsistent events. No batch statistics or global RNG are used.
    """
    clean = _ids(clean)
    counts = noise.get('counts') if isinstance(noise, dict) else None
    if (not isinstance(counts, torch.Tensor) or counts.dtype != torch.long
            or counts.ndim != 3 or counts.size(0) != clean.flatten(1).size(1)
            or counts.size(1) != counts.size(2) or counts.size(2) < 3
            or (counts < 0).any()):
        raise ValueError('incompatible noise counts')
    counts = counts.cpu()
    concepts = counts.size(2)
    _clean(clean, concepts)
    rng = torch.Generator(device='cpu').manual_seed(seed)
    u = torch.rand(clean.shape, generator=rng, dtype=torch.float64).flatten(1)
    # Concatenate the CDFs so sampling needs no [batch,fields,concepts] copy.
    cdf = counts.flatten().cumsum(0)
    ends = cdf.view_as(counts)[:, :, -1]
    sizes = counts.sum(-1)
    key = (torch.arange(counts.size(0)), clean.flatten(1))
    mass = sizes[key]
    rank = ends[key] - mass + (u * mass).long()
    sampled = torch.searchsorted(cdf, rank, right=True) % concepts
    sampled = sampled.masked_fill(mass == 0, 0).view_as(clean)
    return canonical_ids(sampled, concepts)
