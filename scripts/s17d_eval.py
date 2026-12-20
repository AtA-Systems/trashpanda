"""17D CPU final readout. Caller gates one-shot test access; only rates leave evaluate."""
import math
from statistics import fmean

import torch

import s17d_data as data
import s17d_model as model
import s17d_text as text

LANGS = ('en', 'es')
ROUTES = tuple(f'{src}->{dst}' for src in LANGS for dst in LANGS)
ARMS = ('learned', 'rule', 'structured', 'decoder_only')
CONDITIONS = ('common', 'recombined', 'wording')
SLICES = ('direct', 'switched_query', 'decisive', 'irrelevant', 'missing', 'conflict',
          'same_room_duplicate', 'unrelated_conflict')
PAIRS = ('direct_switch', 'direct_decisive', 'direct_irrelevant')
METRICS = SLICES + PAIRS + ('exact', 'code_exact', 'both_languages', 'both_languages_joint',
                             'missed_unsupported', 'false_refusal')
CHUNK = 128


def _keys(obj, expected):
    if type(obj) is not dict or set(obj) != set(expected):
        raise ValueError(f'Expected keys {expected}')
    return obj


def _metrics(gold, codes, decoded, dst):
    """A wrong refusal kind fails exact but is still a refusal. Invalid text is neither kind."""
    exact = decoded[dst] == gold
    both = (decoded['en'] == gold) & (decoded['es'] == gold)
    unsupported = gold >= 8
    refused = decoded[dst] >= 8
    rows = exact.reshape(-1, 8)
    bilingual = both.reshape(-1, 8)
    flags = dict(zip(SLICES, rows.T, strict=True))
    flags.update({key: rows[:, 0] & rows[:, i] for i, key in enumerate(PAIRS, 1)})
    flags.update(exact=exact, code_exact=codes == gold, both_languages=both,
                 both_languages_joint=bilingual[:, 0] & bilingual[:, 1],
                 missed_unsupported=~refused[unsupported], false_refusal=refused[~unsupported])
    return {key: int(value.sum()) / value.numel() for key, value in flags.items()}


def _predict(core, wire, n):
    logits = core(wire)
    if logits.shape != (n, 10) or not torch.isfinite(logits).all():
        raise ValueError('Invalid core output')
    return logits.argmax(-1)


def _score(groups, modules):
    if len(groups) != 128 or any(len(group) != 8 for group in groups):
        raise ValueError('Expected 128 ordered groups of eight')
    examples = [ex for group in groups for ex in group]
    gold = torch.tensor([data.answer(ex) for ex in examples], dtype=torch.long)
    lookup = {lang: {text.answer(i, lang): i for i in range(10)} for lang in LANGS}
    batches = {}
    core = modules['core']
    for offset in range(0, len(examples), CHUNK):
        batch = examples[offset:offset + CHUNK]
        n = len(batch)
        oracle = model.input_wire(model.fields(batch))
        predictions = {('structured', None): _predict(core, oracle, n),
                       ('decoder_only', None): gold[offset:offset + n]}
        for src in LANGS:
            slots = modules[f'enc_{src}'].encode(text.input_tokens(batch, src))
            predictions['learned', src] = _predict(core, slots, n)
            predictions['rule', src] = model.rule(slots)
        for key, codes in predictions.items():
            if codes.shape != (n,) or codes.dtype != torch.long or ((codes < 0) | (codes > 9)).any():
                raise ValueError('Invalid answer codes')
            wire = model.answer_wire(codes)
            rows = [codes]
            for dst in LANGS:
                outputs = modules[f'dec_{dst}'].decode(wire)
                if len(outputs) != n:
                    raise ValueError('Invalid decoder coverage')
                rows.append(torch.tensor([-1 if o.exhausted else lookup[dst].get(o.text, -1)
                                          for o in outputs]))
            batches.setdefault(key, []).append(torch.stack(rows))

    # Source-independent controls share predictions, not additional trials.
    result = {arm: {} for arm in ARMS}
    for (arm, src), chunks in batches.items():
        codes, en, es = torch.cat(chunks, dim=1)
        for dst in LANGS:
            rates = _metrics(gold, codes, {'en': en, 'es': es}, dst)
            for source in LANGS if src is None else (src,):
                result[arm][f'{source}->{dst}'] = rates.copy()
    return result


@torch.inference_mode()
def evaluate(start: int, load) -> dict:
    if type(start) is not int or start not in range(3):
        raise ValueError('Invalid 17D start')

    modules = {}
    for name in model.MODULES:
        module = model.make(name, 0, 'cpu')
        module.load_state_dict(load(f'{start}-{name}'), strict=True)
        modules[name] = module.eval()
    result = {arm: {} for arm in ARMS}
    for condition, groups in _keys(data.panels()['test'], CONDITIONS).items():
        for arm, routes in _score(groups, modules).items():
            result[arm][condition] = routes
    return result


def summarize(starts: dict) -> dict:
    """Equal-weight start and route means for each arm and condition."""
    for start in _keys(starts, ('0', '1', '2')).values():
        for arm in _keys(start, ARMS).values():
            for condition in _keys(arm, CONDITIONS).values():
                for route in _keys(condition, ROUTES).values():
                    for rate in _keys(route, METRICS).values():
                        if type(rate) is not float or not math.isfinite(rate) or not 0 <= rate <= 1:
                            raise ValueError('Expected finite float rate in [0, 1]')
    summary = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for condition in CONDITIONS:
            routes = {r: {m: fmean(s[arm][condition][r][m] for s in starts.values())
                          for m in METRICS} for r in ROUTES}
            means = {m: fmean(route[m] for route in routes.values()) for m in METRICS}
            summary[arm][condition] = dict(**means, by_route=routes)
    return summary
