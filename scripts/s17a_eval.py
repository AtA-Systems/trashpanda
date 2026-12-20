"""CPU final readout for exploratory synthetic 17A. Caller gates final access."""
import torch
from torch.nn import functional as F

import s17a_data as data
import s17a_train as train
from s16_core import make_core, run_core
from s16_eval import BankedAnchor
from s16c_eval import _parse
from s16c_train import make_decoder
from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.training import pad_fields

CONDITIONS = ('familiar', 'question', 'full')
CHUNK = 128


def _pairs(flags, other=1):
    # World order is first, second, decisive edit, irrelevant edit.
    return [a and b for a, b in zip(flags[::4], flags[other::4], strict=True)]


def _metrics(outputs, gold):
    routes, symbols = {}, {}
    for dst in train.LANGS:
        parsed = [_parse(o, dst, 'N') for o in outputs[dst]]
        symbols[dst] = [p[0] for p in parsed]
        meaning = [s == t for s, t in zip(symbols[dst], gold, strict=True)]
        form = [p[1] for p in parsed]
        exact = [m and f for m, f in zip(meaning, form, strict=True)]
        routes[dst] = dict(joint=_pairs(exact), meaning=_pairs(meaning), form=_pairs(form),
                           relevant=_pairs(exact, 2), irrelevant=_pairs(exact, 3))
    agreement = _pairs([a is not None and a == b for a, b in zip(symbols['en'], symbols['es'], strict=True)])
    both = [a and b for a, b in zip(routes['en']['joint'], routes['es']['joint'], strict=True)]
    for route in routes.values():
        route.update(agreement=agreement, both_languages=both)
    return routes


def _reason(core, anchor, slots, gold):
    answer = run_core(core, slots)[0].checked(32, 256)
    logits = anchor.classify(answer)
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite anchor read')
    correct = [tasks.ANSWERS[i] == t for i, t in zip(logits.argmax(-1).tolist(), gold, strict=True)]
    return answer, _pairs(correct)


def _prepare(groups, core, anchor):
    panel = {}
    for group, worlds in groups.items():
        rows = [t for world in worlds for t in world]
        batches = panel[group] = []
        for i in range(0, len(rows), CHUNK):
            batch = rows[i:i + CHUNK]
            gold = [tasks.execute(t)[0] for t in batch]
            target = anchor.inputs(pad_fields([tasks.structured_rows(t, 32) for t in batch], 32))
            _, structured = _reason(core, anchor, target, gold)
            batches.append((gold, target, structured))
    return panel


def _bridge(model, tokens, gold, target, structured, core, anchor, decoders):
    full, logits = model(tokens)
    if not torch.isfinite(logits).all() or not torch.isfinite(full.values).all():
        raise ValueError('Nonfinite encoder output')
    # Same deployed mask as 16B, but retain diagnostics per original pair.
    valid = (logits >= 0).scatter(1, logits.argmax(1, keepdim=True), True)
    slots = Slots(full.values.masked_fill(~valid.unsqueeze(-1), 0), valid)
    answer, encoded = _reason(core, anchor, slots, gold)
    outputs = {dst: decoder.decode(answer, style='N') for dst, decoder in decoders.items()}
    cosine = F.cosine_similarity(full.values, target.values, dim=-1)
    per_question = (cosine * target.valid).sum(1) / target.valid.sum(1)
    diagnostics = dict(anchor=encoded, structured=structured,
                       exact_mask=_pairs((valid == target.valid).all(1).tolist()),
                       cosine=per_question.view(-1, 4)[:, :2].mean(1).tolist())
    return outputs, diagnostics


def _score(module, model, groups, panel, core, anchor, decoders):
    control = module == 'control'
    results = {}
    for condition in CONDITIONS:
        by_group = results[condition] = {}
        for group, worlds in groups.items():
            routes = by_group[group] = {}
            for src in train.LANGS if control else (module,):
                texts = data.render_panel({group: worlds}, 'test', condition, src)
                for i, (gold, target, structured) in enumerate(panel[group]):
                    tokens = train.input_tokens(texts[i*CHUNK:(i+1)*CHUNK], src, control)
                    if control:
                        outputs, diagnostics = model.decode(tokens), {}
                    else:
                        outputs, diagnostics = _bridge(model, tokens, gold, target, structured,
                                                       core, anchor, decoders)
                    for dst, metrics in _metrics(outputs, gold).items():
                        route = routes.setdefault(f'{src}->{dst}', {})
                        for key, values in (metrics | diagnostics).items():
                            route.setdefault(key, []).extend(values)
    return results


def _frozen(model, weights):
    model.load_state_dict(weights)
    return model.requires_grad_(False).eval()


@torch.no_grad()
def evaluate(start: int, parent: dict, decoders: dict, load) -> dict:
    """One start; all route arrays follow final world order within task."""
    if type(start) is not int or start not in range(3):
        raise ValueError('Invalid 17A start')
    anchor = _frozen(BankedAnchor(resolve('latent-core-research')), parent['anchor'])
    core = _frozen(make_core(256, 0, 'cpu')[0], parent['core'])
    readers = {lang: _frozen(make_decoder(64, lang, 0, 'cpu'), decoders[lang]) for lang in train.LANGS}
    groups = data.panels()[1]
    panel = _prepare(groups, core, anchor)
    report = {'bridge': {}, 'control': {}}
    for module in train.MODULES:
        system = report['control' if module == 'control' else 'bridge']
        model = train.make_model(module, 0, 'cpu')
        cache = []  # At most four state dicts, never shared between source modules.
        for arm in train.ARMS:
            snapshots = system.setdefault(arm, {})
            fit = load(f'{start}-{module}-{arm}')
            for tag, weights in [('terminal', fit['model']), ('matched', fit['matched'])]:
                if weights is None and tag == 'matched':
                    weights = fit['model']
                for previous, scores in cache:
                    if weights is previous or (weights.keys() == previous.keys() and all(
                            torch.equal(weights[k], previous[k]) for k in weights)):
                        break
                else:
                    scores = _score(module, _frozen(model, weights), groups, panel, core, anchor, readers)
                    cache.append((weights, scores))
                snapshot = snapshots.setdefault(tag, {})
                for condition, tasks_by_name in scores.items():
                    by_group = snapshot.setdefault(condition, {})
                    for group, routes in tasks_by_name.items():
                        by_group.setdefault(group, {}).update(routes)
    return report
