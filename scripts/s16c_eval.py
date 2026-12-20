"""16C greedy decoder readout. The caller verifies packs and gates test access."""
from collections import Counter
from dataclasses import dataclass
import re
from statistics import mean

import torch

import s16_eval as scoring
import s16c_text as text
import s16c_train as train
from s16_core import make_core, run_core
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.tasks import ANSWERS


@dataclass
class _Panel:
    clean: Slots
    installed: dict
    answers: Slots
    gold: list
    reads: list
    blocks: dict
    language_end: int


def _clean(anchor, symbols):
    return anchor.answers(torch.tensor([ANSWERS.index(s) for s in symbols]))


@torch.no_grad()
def cache(parent_pack, groups, device):
    """Run each frozen route once. Language rows precede structured rows, pairs intact."""
    anchor, parts = scoring.prepare(parent_pack, device)
    core = make_core(256, 0, device)[0].requires_grad_(False).eval()
    core.load_state_dict(parent_pack['core'])
    inputs = scoring.cache(anchor, parts, groups, device)
    blocks, answers, gold, reads = {}, [], [], []
    for src in (*train.LANGS, 'structured'):
        if src == 'structured':
            language_end = len(gold)
        for group, batches in inputs.items():
            start = len(gold)
            for routes, targets in batches:
                if any(a == b for a, b in zip(targets[::2], targets[1::2], strict=True)):
                    raise ValueError('Expected distinct answers within each pair')
                answer, _, _ = run_core(core, routes[src])
                logits = anchor.classify(answer)
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite anchor read')
                reads.extend(ANSWERS[i] for i in logits.argmax(-1).tolist())
                answers.append(answer)
                gold.extend(targets)
            blocks[group, src] = slice(start, len(gold))
    joined = Slots(torch.cat([a.values for a in answers]), torch.cat([a.valid for a in answers]))
    installed = {lang: parts[f'decoder_{lang}'] for lang in train.LANGS}
    return _Panel(_clean(anchor, text.SYMBOLS), installed, joined, gold, reads, blocks, language_end)


@torch.no_grad()
def reconstruction(model, lang, anchor):
    """Greedy exact sentences (including EOS), only on permitted training combinations."""
    correct = 0
    for style in ('C', 'N', 'R'):
        symbols = [s for mode, s in text.EXAMPLES if mode == style]
        outputs = model.decode(_clean(anchor, symbols), style=style)
        correct += sum(not o.exhausted and o.text == text.render(lang, style, s)
                       for o, s in zip(outputs, symbols, strict=True))
    return dict(correct=correct, total=len(text.EXAMPLES))


def _decode(model, answer, style, end, installed=False):
    outputs = []
    for i in range(0, end, 512):
        span = slice(i, min(i + 512, end))
        batch = Slots(answer.values[span], answer.valid[span])
        rows = model.decode(batch) if installed else model.decode(batch, style=style)
        if len(rows) != len(batch.values):
            raise ValueError('Decoder batch size mismatch')
        outputs.extend(rows)
    return outputs


def _parse(output, lang, style):
    ids = re.findall(r'\b[ev]\d+\b', output.text)
    symbol = ids[0] if len(ids) == 1 and ids[0] in text.SYMBOLS else None
    form = symbol is not None and not output.exhausted and output.text == text.render(lang, style, symbol)
    return symbol, form, len(ids)


def _pairs(flags):
    return [a and b for a, b in zip(flags[::2], flags[1::2], strict=True)]


@torch.no_grad()
def validate(model, lang, cache):
    """Small training-time readout: pool only the two language sources."""
    result = {}
    for style in ('C', 'N'):
        outputs = _decode(model, cache.answers, style, cache.language_end)
        meaning, form = [], []
        for output, gold in zip(outputs, cache.gold[:cache.language_end], strict=True):
            symbol, exact, _ = _parse(output, lang, style)
            meaning.append(symbol == gold)
            form.append(exact)
        m, f = _pairs(meaning), _pairs(form)
        result[style] = dict(pairs=len(m), both_correct=sum(a and b for a, b in zip(m, f)),
                             meaning=sum(m), form=sum(f))
    return result


def _tokens(sentence):
    return Counter(re.findall(r'\w+|[^\w\s]', sentence))


def _counts(outputs, gold, lang, style, reads=None):
    """Individual counts. Extra = surplus tokens vs requested frame, ignoring order."""
    counts = dict(total=len(gold), meaning=0, form=0, correct=0, terminated=0, exhausted=0,
                  missing=0, multiple=0, invalid=0, extra=0, flags=[])
    if reads is not None:
        counts.update(anchor_agreement=0, anchor_correct=0, correct_given_anchor=0)
    for i, (output, target) in enumerate(zip(outputs, gold, strict=True)):
        symbol, form, n = _parse(output, lang, style)
        ok = symbol == target and form
        counts['meaning'] += symbol == target
        counts['form'] += form
        counts['correct'] += ok
        counts['flags'].append(ok)
        counts['terminated'] += not output.exhausted
        counts['exhausted'] += output.exhausted
        counts['missing'] += n == 0
        counts['multiple'] += n > 1
        counts['invalid'] += n == 1 and symbol is None
        if not form:
            expected = text.render(lang, style, symbol or target)
            counts['extra'] += bool(_tokens(output.text) - _tokens(expected))
        if reads is not None:
            counts['anchor_agreement'] += symbol == reads[i]
            counts['anchor_correct'] += reads[i] == target
            counts['correct_given_anchor'] += reads[i] == target and ok
    return counts


def _delta(flags, reference):
    rows = list(zip(flags, reference, strict=True))
    return dict(total=len(rows), correct=sum(flags), reference=sum(reference),
                gains=rows.count((True, False)), losses=rows.count((False, True)))


def _report(decoded, gold, lang, reads=None):
    result = {}
    for style, outputs in decoded.items():
        counts = result[style] = _counts(outputs, gold, lang, style, reads)
        counts['sample'] = [dict(gold=s, text=o.text, exhausted=o.exhausted)
                            for s, o in zip(gold[:2], outputs[:2])]
        if reads is not None and style != 'R':
            flags = _pairs(counts['flags'])
            counts.update(pair_flags=flags, pairs=len(flags), both_correct=sum(flags))
        if style == 'R':
            subsets = counts['subsets'] = {}
            for name, seen in [('seen', True), ('held_out', False)]:
                for kind in ('all', 'e', 'v'):
                    indices = [i for i, s in enumerate(gold) if (s in text.R_SEEN) == seen
                               and (kind == 'all' or s[0] == kind)]
                    sub = subsets[f'{name}_{kind}'] = _counts(
                        [outputs[i] for i in indices], [gold[i] for i in indices], lang, style,
                        None if reads is None else [reads[i] for i in indices])
                    sub['vs_N'] = _delta(sub['flags'], [result['N']['flags'][i] for i in indices])
    return result


def _read(model, lang, panel, split, installed=False):
    styles = ('C',) if installed else ('C', 'N') if split == 'val' else ('C', 'N', 'R')
    clean = {s: _decode(model, panel.clean, s, len(text.SYMBOLS), installed) for s in styles}
    decoded = {s: _decode(model, panel.answers, s, len(panel.gold), installed) for s in styles}
    integrated = {}
    for (group, src), span in panel.blocks.items():
        integrated.setdefault(group, {})[f'{src}->{lang}'] = _report(
            {s: rows[span] for s, rows in decoded.items()}, panel.gold[span], lang, panel.reads[span])
    return dict(direct=_report(clean, text.SYMBOLS, lang), integrated=integrated)


def _compare(report, reference, label, integrated=False):
    for style, ref in reference.items():
        row = report[style]
        key = 'pair_flags' if integrated and style != 'R' else 'flags'
        row[label] = _delta(row[key], ref[key])
        if style == 'R':
            for name, sub in row['subsets'].items():
                sub[label] = _delta(sub['flags'], ref['subsets'][name]['flags'])


def _summarize(fits, references):
    rates = {}
    for key, snapshots in fits.items():
        parent, lang, width = key.split('-')
        installed = references[parent]['installed'][lang]
        for tag, scores in snapshots.items():
            fresh = fits[f'{parent}-{lang}-256'].get(tag)
            for label, ref in [('vs_installed', installed), ('vs_fresh256', fresh)]:
                if ref is None:
                    continue
                _compare(scores['direct'], ref['direct'], label)
                for group, routes in scores['integrated'].items():
                    for route, report in routes.items():
                        _compare(report, ref['integrated'][group][route], label, integrated=True)
            for routes in scores['integrated'].values():
                for route, report in routes.items():
                    source = 'structured' if route.startswith('structured->') else 'language'
                    for style in ('C', 'N'):
                        row = report[style]
                        rates.setdefault((width, tag, source, style), []).append(row['both_correct'] / row['pairs'])
    macro = {}
    for (width, tag, source, style), values in rates.items():
        bucket = macro.setdefault(width, {}).setdefault(tag, {}).setdefault(source, {})
        bucket[style] = dict(blocks=len(values), paired_accuracy=mean(values))
    return macro


@torch.no_grad()
def evaluate(parents, load, split, device):
    """Standalone readout; pass 'test' only after separate approval. Never decode R on val."""
    if split not in ('val', 'test'):
        raise ValueError('Expected val or test')
    groups = text.panels()[int(split == 'test')]
    references, fits = {}, {}
    for parent, pack in parents.items():
        panel = cache(pack, groups, device)
        reads, installed = {}, {}
        references[str(parent)] = dict(reads=reads, installed=installed)
        for (group, src), span in panel.blocks.items():
            reads.setdefault(group, {})[src] = dict(gold=panel.gold[span], anchor=panel.reads[span])
        for lang in train.LANGS:
            installed[lang] = _read(panel.installed[lang], lang, panel, split, installed=True)
            for width in train.WIDTHS:
                key = f'{parent}-{lang}-{width}'
                state = load(key)
                model = train.make_decoder(width, lang, 0, device).requires_grad_(False).eval()
                snapshots = fits[key] = {}
                for tag, weights in [('terminal', state['model']), ('matched', state['matched'])]:
                    if tag == 'matched' and weights is None:
                        continue
                    model.load_state_dict(weights)
                    snapshots[tag] = _read(model, lang, panel, split)
                del state, weights, model
        del panel
    return dict(split=split, references=references, fits=fits, macro=_summarize(fits, references))
