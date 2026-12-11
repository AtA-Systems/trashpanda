"""Same-world text baselines using the existing native causal-LM training path.

No gold-derived retrieval or task solver enters prompts. Selection is supervised
validation answer NLL; native training remains ordinary packed next-token LM.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from ..config import Config as LMConfig, ModelConfig, DataConfig, TrainingConfig, RuntimeConfig
from ..prepare import prepare_splits
from ..provenance.core import canonical_bytes
from .artifacts import write_json
from .data import identity, load
from .evaluate import _record_list, _profile_call, accuracy_summary
from .interfaces import Context
from .memory import eligible
from .tasks import check_answer, render_answer

DIRECTIONS = (('en', 'en'), ('en', 'es'), ('es', 'en'), ('es', 'es'))
MARKERS = ('input', 'output', 'en', 'es', 'memory', 'none', 'fact', 'episode', 'key', 'value', 'query', 'answer', ';')
SCHEMA = 'trashpanda.cognition.baseline.v1'


def prompt(row: dict, src: str, dst: str, *, retrieval: bool) -> str:
    if (src, dst) not in DIRECTIONS or type(retrieval) is not bool:
        raise ValueError('Unsupported direction or retrieval policy')
    context = Context(row['session'], row['episode'], row['as_of'])
    records = sorted((r for r in _record_list(row) if eligible(r, context)), key=lambda r: r.id) if retrieval else []
    # Serialize the entire small eligible corpus, including distractors, not the
    # gold expected_reads subset. No world/record identifiers become LM tokens.
    memory = ' '.join(f'{r.kind} key {r.key} value {r.value} ;' for r in records) or 'none'
    return f'<bos> input {src} output {dst} memory {memory} query {row["text"][src]} answer'


def tokenizer(vocabulary: dict):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast
    special = ['<pad>', '<bos>', '<eos>', '<unk>']
    words = special + sorted((set().union(*map(set, vocabulary.values())) | set(MARKERS)) - set(special))
    backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token='<unk>'))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>', bos_token='<bos>',
                                  eos_token='<eos>', unk_token='<unk>', model_max_length=192)


def inference_parameters(system) -> dict:
    """Bilingual deployable union, excluding alternative/training-only modules."""
    names = ('core', 'encoder_en', 'encoder_es', 'decoder_en', 'decoder_es', 'anchor.input_projection')
    counts = {name: sum(p.numel() for p in system.get_submodule(name).parameters()) for name in names}
    return dict(modules=counts, total=sum(counts.values()),
                en_en=sum(counts[n] for n in ('core', 'encoder_en', 'decoder_en', 'anchor.input_projection')))


def matched_model(vocab_size: int, target: int, *, context_length=192) -> ModelConfig:
    if target < 1:
        raise ValueError('Parameter target must be positive')
    candidates = [ModelConfig(vocab_size, layers, width, 4 * width, context_length, 4)
                  for width in range(32, 513, 32) for layers in range(1, 9)]
    selected = min(candidates, key=lambda c: (abs(c.parameter_count() - target), c.num_layers, c.hidden_size))
    if abs(selected.parameter_count() / target - 1) > .1:
        raise ValueError('No parameter match within ten percent')
    return selected


def prepare_baseline(source: Path, output: Path, *, retrieval: bool, context_length=192) -> dict:
    manifest, vocabulary, data = load(source)
    tok = tokenizer(vocabulary)
    output.mkdir(parents=True, exist_ok=False)
    # Test rows are never serialized into the training/selection shards.
    for split in ('train', 'validation'):
        rows = [dict(world=row['world'], episode=row['episode'], direction=f'{src}-{dst}',
                     text=prompt(row, src, dst, retrieval=retrieval) + ' ' + render_answer(row['answer'], dst))
                for row in data[split] for src, dst in DIRECTIONS]
        # Avoid systematically packing a world's four translated gold answers
        # (or an observation and its query) next to each other during training.
        # Metadata is retained for auditing; native preparation consumes text only.
        random.Random(manifest['generation']['seed']).shuffle(rows)
        raw = b''.join(canonical_bytes(row) + b'\n' for row in rows)
        (output / f'{split}.jsonl').write_bytes(raw)
    prepare_splits(output / 'tokens', train_path=output / 'train.jsonl',
                   validation_path=output / 'validation.jsonl', tokenizer=tok, context_length=context_length)
    metadata = dict(schema=SCHEMA, data_identity=identity(manifest), data_payloads=manifest['payloads'],
                    retrieval=retrieval, context_length=context_length, vocabulary=tok.get_vocab(),
                    training_objective='packed next-token LM; explicit BOS, EOS per example; no padding',
                    document_order='deterministically shuffled by corpus seed before packing; metadata is not tokenized',
                    selection='mean per-example answer-token NLL on validation, earliest tie')
    write_json(output / 'baseline.json', metadata)
    return metadata


def configuration(model: ModelConfig, *, seed: int, device: str, output: Path, max_updates: int,
                  batch=32, microbatch=8, interval=100) -> LMConfig:
    # Constant LR: extension to the independently frozen wall-clock ceiling must
    # not silently change the first (parameter-budget) prefix's scheduler.
    return LMConfig(model=model, data=DataConfig(seed=seed, tokenizer_name='local-cognition-baseline'),
                    training=TrainingConfig(batch, microbatch, max_updates * batch * (model.context_length - 1),
                                            interval, 'fp32', device, learning_rate=3e-4, min_lr_ratio=1.,
                                            weight_decay=.01, beta1=.9, beta2=.999, grad_clip=1., seed=seed),
                    runtime=RuntimeConfig(output_dir=str(output)), recipe_name='cognition-baseline')


def _encode(tok, text: str) -> list[int]:
    tokens = tok.encode(text, add_special_tokens=False)
    if tok.unk_token_id in tokens:
        raise ValueError('Baseline text contains an unregistered token')
    return tokens


def examples(rows, tok, *, retrieval: bool, directions=DIRECTIONS):
    return [(row, src, dst, _encode(tok, prompt(row, src, dst, retrieval=retrieval)))
            for row in rows for src, dst in directions]


@torch.no_grad()
def validation_loss(model, tok, rows, *, retrieval: bool, batch=32) -> float:
    if not rows or any(row['split'] != 'validation' for row in rows):
        raise ValueError('Selection requires validation rows only')
    model.eval()
    samples = examples(rows, tok, retrieval=retrieval)
    losses = []
    for start in range(0, len(samples), batch):
        group = samples[start:start + batch]
        sequences, prefixes = [], []
        for row, _, dst, prefix in group:
            sequences.append(prefix + _encode(tok, render_answer(row['answer'], dst)) + [tok.eos_token_id])
            prefixes.append(len(prefix))
        length = max(map(len, sequences))
        if length > model.config.context_length:
            raise ValueError('Baseline example exceeds its context budget')
        tokens = torch.tensor([s + [tok.pad_token_id] * (length - len(s)) for s in sequences], device=model.device)
        attention = tokens != tok.pad_token_id
        logits = model(input_ids=tokens[:, :-1], attention_mask=attention[:, :-1]).logits
        per_token = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction='none')
        for i, (prefix, sequence) in enumerate(zip(prefixes, sequences)):
            losses.append(float(per_token[i, prefix - 1:len(sequence) - 1].mean()))
    value = sum(losses) / len(losses)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite baseline validation loss')
    return value


@torch.no_grad()
def decode(model, tok, prompts: list[list[int]], *, cap=8) -> list[tuple[str, bool, int]]:
    if not prompts or cap < 1:
        raise ValueError('Empty prompts or invalid decode cap')
    size = max(map(len, prompts))
    if size + cap > model.config.context_length:
        raise ValueError('Baseline prompt exceeds its decode/context budget')
    model.eval()
    tokens = torch.tensor([[tok.pad_token_id] * (size - len(p)) + p for p in prompts], device=model.device)
    mask = tokens != tok.pad_token_id
    completed = [None] * len(prompts)
    for step in range(cap):
        positions = mask.long().cumsum(-1).sub(1).clamp_min(0)
        logits = model(input_ids=tokens, attention_mask=mask, position_ids=positions).logits[:, -1]
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite baseline logits')
        logits[:, [tok.pad_token_id, tok.bos_token_id]] = -torch.inf
        next_token = logits.argmax(-1)
        tokens = torch.cat((tokens, next_token[:, None]), dim=1)
        mask = torch.cat((mask, torch.ones_like(next_token[:, None], dtype=torch.bool)), dim=1)
        for i, value in enumerate(next_token.tolist()):
            if completed[i] is None and value == tok.eos_token_id:
                completed[i] = step
        if all(value is not None for value in completed):
            break
    return [(tok.decode(tokens[i, size:size + (end if end is not None else cap)].tolist(),
                        skip_special_tokens=False), end is None, end + 1 if end is not None else cap)
            for i, end in enumerate(completed)]


@torch.no_grad()
def evaluate(model, tok, data, split, *, retrieval: bool, seed: int, batch=32, profile_flops=False) -> dict:
    if split not in ('validation', 'test') or not data[split]:
        raise ValueError('Explicit nonempty held-out split required')
    started = time.perf_counter()
    observations, variants = {}, {}
    for src, dst in DIRECTIONS:
        samples = examples(data[split], tok, retrieval=retrieval, directions=((src, dst),))
        results, total_flops = [], 0
        for start in range(0, len(samples), batch):
            group = samples[start:start + batch]
            answers, flops = _profile_call(profile_flops, lambda: decode(model, tok, [sample[3] for sample in group]))
            total_flops += flops
            for (row, _, _, _), (text, exhausted, steps) in zip(group, answers, strict=True):
                results.append(dict(world=row['world'], episode=row['episode'], task=row['task_family'],
                                    depth=row['depth'], semantic=not exhausted and check_answer(text, row['answer'], dst),
                                    raw=not exhausted and text == render_answer(row['answer'], dst),
                                    decode_failure=exhausted, generated_tokens=steps,
                                    emitted_unknown=not exhausted and check_answer(text, 'unknown', dst),
                                    missing=row['answer'] == 'unknown'))
        name = f'{src}-{dst}'
        observations[name] = results
        variants[name] = accuracy_summary(results)
        variants[name]['tasks'] = {task: accuracy_summary([r for r in results if r['task'] == task])
                                  for task in sorted({r['task'] for r in results})}
        variants[name]['difficulty'] = {
            f'{task}:depth{depth}': accuracy_summary([r for r in results if (r['task'], r['depth']) == (task, depth)])
            for task, depth in sorted({(r['task'], r['depth']) for r in results})}
        if profile_flops:
            variants[name]['dense_attention_flops'] = total_flops
    return dict(schema=SCHEMA, seed=seed, split=split, retrieval=retrieval,
                observations=observations, variants=variants, wall_seconds=time.perf_counter() - started,
                parameters=sum(p.numel() for p in model.parameters()),
                retrieval_policy='all eligible records as text, not oracle selection' if retrieval else 'none')
