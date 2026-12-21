"""Per-member CPU diagnostics for synthetic readers and the frozen 18B baseline."""
import torch
from torch.nn import functional as F

from .s18b_noise import canonical_ids
from .s18b_prepare import BOS, EOS, LANGS
from .s18b_system import argmax
from .s18b2_route import field_mask


def _facts(ids):
    # Eight categorical IDs (<128) fit losslessly in 56 bits. Sorting retains
    # duplicate records and ignores only the order, not the role bindings.
    packed = (ids << (7 * torch.arange(8))).sum(-1)
    return packed.sort(dim=1).values


@torch.inference_mode()
def evaluate(encoder, system, batch, lang) -> dict[str, torch.Tensor]:
    """Keep member order; gold interventions affect only their own core scores.

    Auxiliary exact matches are positional, over both sides' supervised sites.
    The original encoder has no link, start or unit heads.
    """
    if lang not in LANGS or system.arm != 'categorical':
        raise ValueError('expected a categorical EN/ES route')
    if system.training or (encoder is not None and encoder.training):
        raise ValueError('evaluation requires eval mode')
    parts, codec = system.parts, system.codec
    concepts = len(codec.table)
    result = {}
    predictions = []
    for side, query in (('p', False), ('q', True)):
        tokens = batch[side + '_tokens']
        if encoder is None:
            ids = argmax(parts['enc_' + lang](tokens, query))
        else:
            out = encoder(tokens, query)
            ids = argmax(out['fields'])
            content = tokens.ne(0) & tokens.ne(BOS) & tokens.ne(EOS)
            checks = {
                'links': argmax(out['links']).eq(batch[side + '_links'])
                         | ~field_mask(batch[side + '_fields']),
                'starts': out['starts'].ge(0.5).eq(batch[side + '_starts']) | ~content,
                'units': argmax(out['units']).eq(batch[side + '_unit_ids']) | ~content[..., None],
            }
            for name, check in checks.items():
                result[name] = check.flatten(1).all(1) & result.get(name, True)
        predictions.append(canonical_ids(ids, concepts))

    p, q = predictions
    gp, gq = batch['p_fields'], batch['q_fields']
    target = _facts(gp)
    result['passage'] = _facts(p).eq(target).all(1)
    result['query'] = q.eq(gq).flatten(1).all(1)
    result['joint'] = result['passage'] & result['query']
    result['fields'] = p.eq(gp).flatten(1).all(1) & result['query']
    if encoder is None:
        result['hard_passage'] = result['passage']
    else:
        hard = argmax(encoder(batch['p_tokens'], False, hard=True)['fields'])
        result['hard_passage'] = _facts(canonical_ids(hard, concepts)).eq(target).all(1)

    for name, facts, question in (('core', p, q), ('gold_facts', gp, q),
                                  ('gold_query', p, gq), ('gold_core', gp, gq)):
        events = codec.events(torch.cat((facts, question), dim=1))
        answer = codec.answers(argmax(parts['core'](events)))
        valid = answer.valid.any(1)
        result[name] = valid & codec.unpack_answers(answer).eq(batch['codes']).all(1)
        if name == 'core':
            for dst in LANGS:
                text = parts['dec_' + dst].decode(answer, BOS, EOS)
                result[dst] = F.pad(text.masked_fill(~valid[:, None], 0), (0, 32 - text.size(1)))
    return result
