"""Frozen 16D composition. The caller supplies verified, parent-bound CPU weights."""
import random

PARENTS = (13100, 13101, 13102)
LANGS = ('en', 'es')
TASKS = ('one', 'early', 'late', 'variables')
CONDITIONS = ('C', 'N', 'P')
PAIRS = 128
SEED = 160342
CONFIGS = {
    'installed': (None, None, None), 'fresh': (256, 256, 256),
    'compact': (128, 256, 64), 'language': (256, 256, 64),
    'reasoning': (128, 512, 64), 'light': (128, 128, 64),
    'bridge': (128, None, 64),
}


def panel():
    import s16_data as a
    import s16b_data as b
    import s16c_text as c
    from trashpanda.cognition import tasks

    rng = random.Random(SEED)
    prior = c.panels()[2]
    blocked = prior.copy()
    groups = {g: [b._fresh(rng, g, blocked) for _ in range(PAIRS)] for g in TASKS}
    keys = {a.facts(pair) for pairs in groups.values() for pair in pairs}
    if len(keys) != PAIRS * len(TASKS) or keys & prior:
        raise ValueError('Repeated scoring facts')
    for pairs in groups.values():
        for left, right in pairs:
            if tasks.execute(left)[0] == tasks.execute(right)[0]:
                raise ValueError('Identical targets')
    return groups


def exposure(groups):
    """Count training fact overlap separately from reuse of evaluation facts."""
    import s16_data as a
    import s16b_data as b

    excluded_a, excluded_b = a.panels()[2], b.panels()[2]
    seen_a = {a.facts(pair) for step in range(3000) for pair in a.batch(step, excluded_a)}
    seen_b = {a.facts([task]) for step in range(5000)
              for task, _ in b.batch(step, excluded_b)[::2]}
    return {g: [sum(a.facts(pair) in pool for pair in pairs) for pool in (seen_a, seen_b)]
            for g, pairs in groups.items()}


def _metrics(outputs, gold, reads, lang, style):
    from s16c_eval import _parse, _pairs
    from s16c_text import render

    parsed = [_parse(o, lang, style) for o in outputs]
    meaning = [p[0] == t for p, t in zip(parsed, gold, strict=True)]
    form = [p[1] for p in parsed]
    exact = [a and b for a, b in zip(meaning, form, strict=True)]
    text = [o.text == render(lang, style, t) for o, t in zip(outputs, gold, strict=True)]
    return dict(joint=_pairs(exact), meaning=_pairs(meaning), form=_pairs(form),
                anchor=_pairs([r == t for r, t in zip(reads, gold, strict=True)]),
                single=sum(exact), without_eos=sum(text))


def models(pack, weights):
    """Map installed modules to None and independent terminal fits to their widths."""
    import s16_eval
    from s16_core import make_core
    from s16b_train import make_encoder, Tokenizer
    from s16b_text import vocab
    from s16c_train import make_decoder

    anchor, parts = s16_eval.prepare(pack, 'cpu')
    def load(module, state):
        module.load_state_dict(state)
        return module.requires_grad_(False).eval()

    enc, core, dec = {}, {}, {}
    for e, k, d in CONFIGS.values():
        if k not in core:
            core[k] = load(make_core(k or 256, 0, 'cpu')[0], pack['core'] if k is None else weights['core', k])
        for lang in LANGS:
            if (e, lang) not in enc:
                enc[e, lang] = parts['encoder_'+lang] if e is None else load(
                    make_encoder(e, Tokenizer(vocab(lang)), 0, 'cpu'), weights['encoder', e, lang])
            if (d, lang) not in dec:
                dec[d, lang] = parts['decoder_'+lang] if d is None else load(
                    make_decoder(d, lang, 0, 'cpu'), weights['decoder', d, lang])
    return anchor, enc, core, dec


def evaluate(groups, modules, progress=None):
    """One parent, same pair order across every route. No training or gradient state."""
    import torch
    from s16_eval import _encode
    from s16_core import run_core
    from s16b_data import panel_rows
    from s16b_text import render
    from trashpanda.cognition.tasks import ANSWERS, execute

    anchor, enc, core, dec = modules
    report = {name: {c: {} for c in (('C',) if name == 'installed' else CONDITIONS)}
              for name in CONFIGS}
    with torch.no_grad():
        for condition in CONDITIONS:
            style = 'C' if condition == 'C' else 'N'
            for group, pairs in groups.items():
                rows = panel_rows({group: pairs}, 'test', condition)
                gold = [execute(task)[0] for task, _ in rows]
                for src in LANGS:
                    texts = [render(task, src, family) for task, family in rows]
                    inputs, answers = {}, {}
                    for name, (e, k, d) in CONFIGS.items():
                        if condition not in report[name]:
                            continue
                        if e not in inputs:
                            inputs[e] = _encode(enc[e, src], texts, 'cpu').checked(32, 256)
                        if (e, k) not in answers:
                            answer = run_core(core[k], inputs[e])[0].checked(32, 256)
                            logits = anchor.classify(answer)
                            if not torch.isfinite(logits).all():
                                raise ValueError('Nonfinite anchor read')
                            answers[e, k] = answer, [ANSWERS[i] for i in logits.argmax(-1).tolist()]
                        answer, reads = answers[e, k]
                        routes = report[name][condition].setdefault(group, {})
                        for dst in LANGS:
                            decoder = dec[d, dst]
                            outputs = decoder.decode(answer) if d is None else decoder.decode(answer, style=style)
                            routes[f'{src}->{dst}'] = _metrics(outputs, gold, reads, dst, style)
                if progress:
                    progress(condition, group)
    return report
