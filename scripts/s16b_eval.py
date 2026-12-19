"""Portable 16B readout. The caller supplies verified parents and final fit payloads."""
import torch
from torch.nn import functional as F

import s16_eval as scoring
import s16b_data as data
import s16b_text as text
import s16b_train as train
from s16_core import make_core
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Tokenizer
from trashpanda.cognition.training import pad_fields


def _predict(model, tokens, target):
    full, logits = model(tokens)
    if not torch.isfinite(logits).all() or not torch.isfinite(full.values).all():
        raise ValueError('Nonfinite encoder output')
    valid = (logits >= 0).scatter(1, logits.argmax(1, keepdim=True), True)
    loss = train.encoder_loss(full, logits, target)
    cosine = F.cosine_similarity(full.values, target.values, dim=-1)[target.valid]
    metrics = dict(loss=loss.item(), exact_mask=(valid == target.valid).all(1).float().mean().item(),
                   cosine=cosine.mean().item())
    return Slots(full.values.masked_fill(~valid.unsqueeze(-1), 0), valid), metrics


@torch.no_grad()
def diagnostics(model, anchor, tokens, fields):
    """Exact deployed masks per question; pre-mask cosine per target-valid slot."""
    return _predict(model, tokens, anchor.inputs(fields))[1]


def _comparison(flags, control, families, family):
    pairs = [(p, n) for p, n, f in zip(flags, control, families, strict=True) if f == family]
    return dict(pairs=len(pairs), P=sum(p for p, _ in pairs), control=sum(n for _, n in pairs),
                gains=pairs.count((True, False)), losses=pairs.count((False, True)))


def _panel(groups, split, anchor, device):
    panel = {}
    for group, pairs in groups.items():
        rows = {c: data.panel_rows({group: pairs}, split, c) for c in ('C', 'N', 'P', 'control')}
        batch = [task for task, _ in rows['C']]
        fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], 32).to(device)
        panel[group] = rows, anchor.inputs(fields), [tasks.execute(t)[0] for t in batch]
    return panel


def _read(model, lang, panel, core, parts, structured, device, *, installed=False):
    report = {}
    for group, (rows, target, gold) in panel.items():
        scores = report[group] = {}
        for condition, batch in rows.items():
            if installed and condition != 'C':
                continue
            texts = [tasks.render(t, lang, 0) if installed else text.render(t, lang, f) for t, f in batch]
            tokens = model.tokenizer.batch(texts)
            if tokens.eq(Tokenizer.UNK).any():
                raise ValueError('Unknown input token')
            slots, metrics = _predict(model, tokens.to(device), target)
            cached = {group: [({lang: slots}, gold)]}
            routes = scoring.evaluate(core, cached, parts, sources=(lang,))[group]
            scores[condition] = dict(diagnostics=metrics, routes=routes)
            for route, counts in routes.items():
                reference = structured[group]['structured->' + route.split('->')[1]]['flags']
                counts['structured_pairs'] = sum(reference)
                counts['structured_both_correct'] = sum(
                    ok and ref for ok, ref in zip(counts['flags'], reference, strict=True))
        if not installed:
            families = [f for _, f in rows['P'][::2]]
            scores['P']['families'] = families
            for route, counts in scores['P']['routes'].items():
                control = scores['control']['routes'][route]['flags']
                counts['vs_control'] = {f: _comparison(counts['flags'], control, families, f)
                                        for f in sorted(set(families))}
    return report


@torch.no_grad()
def evaluate(parents, load, split, device):
    """Score each reference once per parent. All flags follow panel order within task."""
    if split not in ('val', 'test'):
        raise ValueError('Expected val or test')
    groups = data.panels()[int(split == 'test')]
    references, fits = {}, {}
    for parent, pack in parents.items():
        anchor, parts = scoring.prepare(pack, device)
        core = make_core(256, 0, device)[0].requires_grad_(False).eval()
        core.load_state_dict(pack['core'])
        panel = _panel(groups, split, anchor, device)
        cached = {g: [({'structured': target}, gold)] for g, (_, target, gold) in panel.items()}
        structured = scoring.evaluate(core, cached, parts, sources=('structured',))
        installed = {}
        references[str(parent)] = dict(structured=structured, installed=installed)
        for lang in train.LANGS:
            args = lang, panel, core, parts, structured, device
            installed[lang] = _read(parts[f'encoder_{lang}'], *args, installed=True)
            tokenizer = Tokenizer(text.vocab(lang))
            for width in train.WIDTHS:
                key = f'{parent}-{lang}-{width}'
                state = load(key)
                model = train.make_encoder(width, tokenizer, 0, device).requires_grad_(False).eval()
                snapshots = fits[key] = {}
                for tag, weights in [('terminal', state['model']), ('matched', state['matched'])]:
                    if tag == 'matched' and weights is None:
                        continue
                    model.load_state_dict(weights)
                    snapshots[tag] = _read(model, *args)
                del state, weights, model
    return dict(split=split, references=references, fits=fits)
