"""Exploratory 17VC CPU readout. Outputs are 16C N typed symbols, not room prose."""
import numpy as np
import torch
from torch.nn import functional as F

import s17vc_data as data
import s17vc_text as text
from s16_core import make_core
from s16_eval import BankedAnchor
from s16b_train import make_encoder
from s16c_train import make_decoder
from s17a_eval import _frozen, _metrics, _pairs, _reason
from s17a_summary import DIRECTIONS, METRICS, STARTS, WORLDS, _keys, _routes
from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Tokenizer
from trashpanda.cognition.training import pad_fields

CONDITIONS = ('common', 'expanded', 'recombined', 'wording')
DIAGNOSTICS = ('structured', 'anchor', 'exact_mask', 'cosine', 'query_slot', 'target_room')
CHUNK = 128


def _prepare(worlds, core, anchor):
    if len(worlds) != WORLDS or any(len(world) != 4 for world in worlds):
        raise ValueError('Expected 128 ordered quartets')
    rows = [example for world in worlds for example in world]
    for i in range(0, len(rows), CHUNK):
        batch = rows[i:i + CHUNK]
        problems = [data.task(example) for example in batch]
        gold = [tasks.execute(t)[0] for t in problems]
        fields = pad_fields([tasks.structured_rows(t, 32) for t in problems], 32)
        target = anchor.inputs(fields).checked(32, 256, device='cpu')
        _, structured = _reason(core, anchor, target, gold)
        yield batch, gold, fields, target, structured


def _recovery(anchor, slots, fields):
    """Post-hoc only: all three query copies, and room at the gold fact position."""
    logits = anchor.recover(slots)
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite field read')
    recovered = logits.argmax(-1).masked_fill(~slots.valid[..., None], -1)
    query = fields[:, :3, 4]
    correct = (recovered[:, 16:19, 4] == query).all(1)
    queried = fields[:, :3, 1] == query
    room = ((recovered[:, :3, 2] == fields[:, :3, 2]) & queried).any(1)
    return dict(query_slot=_pairs(correct.tolist()), target_room=_pairs(room.tolist()))


def _score(model, lang, panel, core, anchor, readers):
    routes = {f'{lang}->{dst}': {} for dst in readers}
    for batch, gold, fields, target, structured in panel:
        tokens = model.tokenizer.batch([text.render(f, q, lang, frame) for f, q, frame in batch])
        if (tokens == Tokenizer.UNK).any():
            raise ValueError('Unknown passage token')
        full, logits = model(tokens)
        full = full.checked(32, 256, device='cpu')
        if logits.shape != full.valid.shape or not torch.isfinite(logits).all():
            raise ValueError('Invalid encoder mask logits')
        # Same deployed mask as 17A's bridge. Keep the slots for field diagnostics.
        valid = (logits >= 0).scatter(1, logits.argmax(1, keepdim=True), True)
        slots = Slots(full.values, valid).checked(32, 256, device='cpu')
        answer, encoded = _reason(core, anchor, slots, gold)
        outputs = {dst: reader.decode(answer, style='N') for dst, reader in readers.items()}
        cosine = F.cosine_similarity(full.values, target.values, dim=-1)
        similarity = (cosine * target.valid).sum(1) / target.valid.sum(1)
        diagnostics = dict(structured=structured, anchor=encoded,
                           exact_mask=_pairs((valid == target.valid).all(1).tolist()),
                           cosine=similarity.view(-1, 4)[:, :2].mean(1).tolist(),
                           **_recovery(anchor, slots, fields))
        for dst, metrics in _metrics(outputs, gold).items():
            route = routes[f'{lang}->{dst}']
            for name, values in (metrics | diagnostics).items():
                route.setdefault(name, []).extend(values)
    return routes


@torch.no_grad()
def evaluate(start: int, parent: dict, decoders: dict, load) -> dict:
    """Score one start against the original frozen MS2 parent in test world order."""
    if type(start) is not int or start not in range(3):
        raise ValueError('Invalid 17VC start')
    _keys(decoders, data.LANGS)
    anchor = _frozen(BankedAnchor(resolve('latent-core-research')), parent['anchor'])
    core = _frozen(make_core(256, 0, 'cpu')[0], parent['core'])
    readers = {lang: _frozen(make_decoder(64, lang, 0, 'cpu'), decoders[lang]) for lang in data.LANGS}
    groups = _keys(data.panels()['test'], CONDITIONS)
    panels = {c: list(_prepare(groups[c], core, anchor)) for c in CONDITIONS}
    result = {arm: {c: {} for c in CONDITIONS} for arm in data.ARMS}
    for lang in data.LANGS:
        model = make_encoder(128, Tokenizer(text.vocab(lang)), 0, 'cpu')
        for arm in data.ARMS:
            _frozen(model, load(f'{start}-{lang}-{arm}'))
            for condition, panel in panels.items():
                result[arm][condition].update(_score(model, lang, panel, core, anchor, readers))
    return result


def _breakdown(values, reduce):
    return dict(**reduce(values),
                by_start={s: reduce(values[i]) for i, s in enumerate(STARTS)},
                by_route={r: reduce(values[:, i]) for i, r in enumerate(DIRECTIONS)})


def _means(values):
    return {k: float(values[..., i, :].mean()) for i, k in enumerate(METRICS + DIAGNOSTICS)}


def _paired(diff):
    return dict(delta=float(diff.mean()), gains=int((diff > 0).sum()), losses=int((diff < 0).sum()))


def summarize(starts_dict: dict) -> dict:
    """Means and paired joint transitions; counts pool start × route × world."""
    for start in _keys(starts_dict, STARTS).values():
        for arm in _keys(start, data.ARMS).values():
            for routes in _keys(arm, CONDITIONS).values():
                _routes(routes, DIAGNOSTICS)
    summary = {}
    for condition in CONDITIONS:
        row = summary[condition] = {}
        joint = {}
        for arm in data.ARMS:
            values = np.array([[[starts_dict[s][arm][condition][r][k] for k in METRICS + DIAGNOSTICS]
                                for r in DIRECTIONS] for s in STARTS], dtype=float)
            joint[arm] = values[:, :, METRICS.index('joint')]
            row[arm] = _breakdown(values, _means)
        row['expanded_vs_base'] = _breakdown(joint['expanded'] - joint['base'], _paired)
    return summary
