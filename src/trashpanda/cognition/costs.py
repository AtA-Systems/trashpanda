"""Measured dense/attention FLOPs; explicit sampling for the historical M1 run."""
from __future__ import annotations

from contextlib import contextmanager
import math
import random
import statistics

import torch
from torch.utils.flop_counter import FlopCounterMode

from ..model import causal_loss
from .config import STAGES
from .training import DEPTHS, objective, stage_parameters

METHODOLOGY = {
    'multiply_add': 2,
    'implementation': 'torch.utils.flop_counter.FlopCounterMode dispatch formulas',
    'included': 'registered dense/attention matrix products, forward and actual backward (including frozen-path input gradients)',
    'excluded': 'unregistered elementwise/normalization/softmax/loss/optimizer operations, indexing, tokenization, SQLite, I/O and transfers',
    'claim': 'dense/attention FLOPs estimate, not total executed machine instructions or a hardware performance counter',
}


@contextmanager
def frozen_parameters(module):
    flags = [(parameter, parameter.requires_grad) for parameter in module.parameters()]
    try:
        module.requires_grad_(False)
        yield
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)


def _count(call):
    with FlopCounterMode(display=False) as counter:
        call()
    return counter.get_total_flops(), {str(op): int(n) for op, n in counter.get_flop_counts()['Global'].items()}


def lm_update_flops(model, dataset, *, batch: int, microbatch: int) -> dict:
    if batch <= 0 or microbatch <= 0 or batch % microbatch:
        raise ValueError('Invalid profiling batch')
    model.train()
    def work():
        model.zero_grad(set_to_none=True)
        for start in range(0, batch, microbatch):
            x, y = dataset.batch([(start + i) % len(dataset) for i in range(microbatch)])
            (causal_loss(model, x.to(model.device), y.to(model.device)) * (microbatch / batch)).backward()
    count, ops = _count(work)
    model.zero_grad(set_to_none=True)
    if not count:
        raise ValueError('Profiler recorded no matrix operations')
    return dict(training_flops_per_update=count, operations=ops, methodology=METHODOLOGY,
                lengths='all native packed rows have identical fixed length; no data-dependent execution')


def cognition_training_estimate(system, data, *, samples_per_stage=32) -> dict:
    """Replay the original sampler; uniformly sample updates without training.

    Final weights provide shapes/frozen paths, not replayed learning. Original
    optimizer updates are NOT repeated. Eligibility/query-dependent retrieval
    microcosts are excluded; all anchor/module paths are included. Validation
    matrix work is measured once per stage and multiplied by validation count.
    """
    cfg = system.config
    if type(samples_per_stage) is not int or not 2 <= samples_per_stage <= cfg.updates:
        raise ValueError('Need at least two sampled updates per stage, within the budget')
    rng = torch.Generator().manual_seed(cfg.seed)
    selection = random.Random(0)
    results = []
    for stage in STAGES:
        stage_parameters(system, stage)
        system.train()
        selected = set(selection.sample(range(cfg.updates), samples_per_stage))
        samples, operations = [], set()
        for update in range(cfg.updates):
            indices = torch.randint(len(data['train']), (cfg.batch,), generator=rng).tolist()
            depth = DEPTHS[torch.randint(len(DEPTHS), (), generator=rng)]
            if update not in selected:
                continue
            rows = [data['train'][i] for i in indices]
            def work():
                system.zero_grad(set_to_none=True)
                for start in range(0, len(rows), cfg.microbatch):
                    losses, _ = objective(system, stage, rows[start:start + cfg.microbatch], depth)
                    (losses.mean() * cfg.microbatch / cfg.batch).backward()
            count, ops = _count(work)
            samples.append(dict(update=update + 1, depth=depth, flops=count))
            operations.update(ops)
        values = [r['flops'] for r in samples]
        mean = statistics.mean(values)
        se = statistics.stdev(values) / math.sqrt(len(values)) * math.sqrt((cfg.updates - len(values)) / (cfg.updates - 1))
        # Disable only fused eval fastpaths while profiling; do not use this
        # instrumentation for research predictions or change model weights.
        previous = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            system.eval()
            def validation():
                with torch.no_grad():
                    for start in range(0, len(data['validation']), cfg.batch):
                        objective(system, stage, data['validation'][start:start + cfg.batch], 4)
            with frozen_parameters(system):
                validation_flops, validation_ops = _count(validation)
        finally:
            torch.backends.mha.set_fastpath_enabled(previous)
        validations = (cfg.updates + cfg.validation_every - 1) // cfg.validation_every
        result = dict(stage=stage, updates=cfg.updates, sampled_updates=samples,
                      training_flops_estimate=mean * cfg.updates,
                      training_flops_sampling_interval=[max(0., mean - 1.96 * se) * cfg.updates,
                                                        (mean + 1.96 * se) * cfg.updates],
                      validation_flops=validation_flops * validations,
                      operations=sorted(operations | set(validation_ops)))
        results.append(result)
        print(f'FLOPS stage={stage} training={result["training_flops_estimate"]:.0f}', flush=True)
    system.zero_grad(set_to_none=True)
    return dict(schema='trashpanda.cognition.cost.v1', seed=cfg.seed, methodology=METHODOLOGY,
                sampling='32 uniform update indices per stage by default; seed 0; original sampler stream; finite-population normal interval',
                caveat='shape/path estimate on final weights, not a replay of original learning or a measured historical profiler trace',
                stages=results, training_flops_estimate=sum(r['training_flops_estimate'] for r in results),
                validation_flops=sum(r['validation_flops'] for r in results))


def cognition_inference_estimate(system, data, reference_report, *, sample_worlds=64):
    from collections import defaultdict
    from dataclasses import asdict
    from ..bench.stats import bootstrap
    from .evaluate import evaluate
    worlds = sorted({row['world'] for row in data['test']})
    selected = set(random.Random(0).sample(worlds, min(sample_worlds, len(worlds))))
    rows = [row for row in data['test'] if row['world'] in selected]
    for variant, observations in reference_report['observations'].items():
        if len({r['world'] for r in observations} & selected) < 2:
            raise ValueError(f'Frozen cost sample has too few worlds for {variant}; do not silently extrapolate')
    previous = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        measured = evaluate(system.eval(), {'test': rows}, 'test', protocol='research', profile_flops=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)
    estimates = {}
    for variant, observations in measured['observations'].items():
        totals = defaultdict(int)
        for row in observations:
            totals[row['world']] += row['dense_attention_flops']
        population_worlds = len({r['world'] for r in reference_report['observations'][variant]})
        interval = bootstrap(list(totals.values()), lambda v: sum(v) / len(v), resamples=1000, seed=0)
        estimates[variant] = dict(sampled_worlds=len(totals), population_worlds=population_worlds,
                                  full_cohort_flops_estimate=interval.value * population_worlds,
                                  full_cohort_interval=[v * population_worlds for v in interval.ci],
                                  measured_world_totals=dict(sorted(totals.items())),
                                  original_wall_seconds=reference_report['variants'][variant]['wall_seconds'])
    return dict(methodology=METHODOLOGY, variants=estimates, sample_seed=0,
                sample_worlds=sorted(selected), profiling_wall_seconds=measured['wall_seconds'],
                caveat='Uniform whole-world sample, scaled by cohort worlds; fused eval fastpaths disabled for dispatch visibility. Profiling time is not inference latency; original quality reports remain authoritative.')
