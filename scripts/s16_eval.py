"""16A paired evaluation with frozen 13D interfaces and replaceable core."""
import re

import torch

from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Anchor, TextDecoder, TextEncoder, Tokenizer

_PREFIX = {'en': {'e': 'The destination is', 'v': 'The value is'},
           'es': {'e': 'El destino es', 'v': 'El valor es'}}
_SOURCES = ('structured', 'en', 'es')
_BATCH_PAIRS = 64


class BankedAnchor(Anchor):
    """Separate fact and query banks without changing the anchor weights."""

    def inputs(self, fields):
        half = fields.size(1) // 2
        if fields.size(1) % 2 or fields[:, half:].any():
            raise ValueError('Expected equal banks and an empty second bank')
        return self.project(fields)

    def project(self, fields):
        """Project prevalidated fields without a data-dependent host check."""
        half = fields.size(1) // 2
        banks = fields.clone()
        banks[:, half:, 0] = fields[:, :half, 0].ne(0).long() * tasks.FIELDS.index('get')
        banks[:, half:, 4:] = fields[:, :half, 4:]
        banks[:, :half, 4:] = 0
        return super().inputs(banks)


def prepare(parent: dict, device):
    """Load only the shared interfaces; the caller supplies each core separately."""
    config = resolve('latent-core-research')

    def load(module, key):
        module.load_state_dict(parent[key])
        return module.to(device).requires_grad_(False).eval()

    anchor = load(BankedAnchor(config), 'anchor')
    parts = {}
    for lang in _PREFIX:
        tokenizer = Tokenizer(parent['vocab'][lang])
        for kind, cls in [('encoder', TextEncoder), ('decoder', TextDecoder)]:
            key = f'{kind}_{lang}'
            parts[key] = load(cls(config, tokenizer), key)
    return anchor, parts


def _encode(encoder, texts, device):
    tokens = encoder.tokenizer.batch(texts)
    if tokens.eq(Tokenizer.UNK).any():
        raise ValueError('Unknown input token')
    full, logits = encoder(tokens.to(device))
    if not torch.isfinite(logits).all() or not torch.isfinite(full.values).all():
        raise ValueError('Nonfinite encoder output')
    valid = (logits >= 0).scatter(1, logits.argmax(1, keepdim=True), True)
    return Slots(full.values.masked_fill(~valid.unsqueeze(-1), 0), valid)


@torch.no_grad()
def cache(anchor, parts, groups, device):
    """Keep pairs adjacent and intact within each batch of at most 128 inputs."""
    cached = {}
    capacity = anchor.wire.input_slots
    for group, pairs in groups.items():
        batches = cached[group] = []
        for start in range(0, len(pairs), _BATCH_PAIRS):
            chunk = pairs[start:start + _BATCH_PAIRS]
            if any(len(pair) != 2 for pair in chunk):
                raise ValueError('Expected task pairs')
            batch = [task for pair in chunk for task in pair]
            gold = [tasks.execute(task)[0] for task in batch]
            rows = [tasks.structured_rows(t, capacity) for t in batch]
            fields = torch.tensor([r + [(0,) * 6] * (capacity - len(r)) for r in rows], device=device)
            inputs = {'structured': anchor.inputs(fields)}
            for lang in _PREFIX:
                texts = [tasks.render(t, lang, 0) for t in batch]
                inputs[lang] = _encode(parts[f'encoder_{lang}'], texts, device)
            batches.append((inputs, gold))
    return cached


def _score(output, gold, lang):
    if output.exhausted:
        return False, False
    ids = re.findall(r'\b[ev]\d+\b', output.text)
    if len(ids) != 1 or ids[0] not in tasks.ENTITIES + tasks.VALUES:
        return False, False
    symbol = ids[0]
    canonical = f'{_PREFIX[lang][symbol[0]]} {symbol}.'
    return symbol == gold, output.text == canonical


@torch.no_grad()
def evaluate(core, cached, parts, sources=_SOURCES):
    """Count correct/form-faithful presentations and both-correct pairs in input order."""
    from s16_core import run_core

    results = {}
    for group, batches in cached.items():
        directions = results[group] = {
            f'{src}->{dst}': dict(pairs=0, both_correct=0, flags=[], correct=0, fidelity=0)
            for src in sources for dst in _PREFIX
        }
        for inputs, gold in batches:
            for src in sources:
                answer, _, _ = run_core(core, inputs[src])
                for dst in _PREFIX:
                    counts = directions[f'{src}->{dst}']
                    outputs = parts[f'decoder_{dst}'].decode(answer)
                    correct = []
                    for output, symbol in zip(outputs, gold, strict=True):
                        ok, form = _score(output, symbol, dst)
                        correct.append(ok)
                        counts['correct'] += ok
                        counts['fidelity'] += form
                    flags = [a and b for a, b in zip(correct[::2], correct[1::2], strict=True)]
                    counts['flags'].extend(flags)
                    counts['pairs'] += len(flags)
                    counts['both_correct'] += sum(flags)
    return results
