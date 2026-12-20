"""Training-only, three-fold event calibration. Set CUBLAS_WORKSPACE_CONFIG=:4096:8
before CUDA initialization when running on GPU.
"""
import json
from time import perf_counter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .s18b_noise import fit_noise, fold
from .s18b_prepare import LANGS, digest
from .s18b_system import argmax, components, field_loss, predict_fields


class Fitter:
    """One fresh encoder pair. Flat CPU indices select the same rows for both."""

    def __init__(self, pack, seed, omit_sense, device):
        self.device = device
        labels = pack['labels']
        self.omit = labels.index('sense') if omit_sense else None
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(seed)
            parts = components(pack['manifest']['vocab'], len(labels))
        self.encoders = torch.nn.ModuleDict({l: parts['enc_'+l] for l in LANGS}).to(device)
        self.optimizer = torch.optim.AdamW(self.encoders.parameters(), lr=.0006, foreach=False)
        self.rows = {k: v.flatten(0, 1) for k, v in pack['train'].items()}

    def _take(self, key, indices):
        return self.rows[key].index_select(0, indices).to(device=self.device, dtype=torch.long)

    def _logits(self, lang, indices):
        return predict_fields(self.encoders[lang], self._take('passage_'+lang, indices),
                              self._take('question_'+lang, indices))

    def step(self, indices):
        fields = self._take('fields', indices)
        self.optimizer.zero_grad(set_to_none=True)
        for lang, encoder in self.encoders.items():
            loss = field_loss(self._logits(lang, indices), fields, self.omit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1., foreach=False,
                                           error_if_nonfinite=True)
        self.optimizer.step()

    @torch.inference_mode()
    def predict(self, held, predictions, progress):
        self.encoders.eval()
        for i, indices in enumerate(held.split(64), 1):
            for lang in LANGS:
                predictions[lang].index_copy_(0, indices, argmax(self._logits(lang, indices)).cpu())
            if i % 100 == 0:
                progress()


def _plans(groups, steps):
    assignment = torch.tensor([fold(g) for g in groups])
    plans = []
    for k in range(3):
        held = torch.where(assignment == k)[0]
        train = torch.where(assignment != k)[0]
        if not len(held) or not len(train):
            raise ValueError('expected three nonempty folds')
        # Preserve stream order, wrapping only after the entire complement.
        order = train[torch.arange(steps * 16) % len(train)]
        actual = {groups[i] for i in order.tolist()}
        if actual != {groups[i] for i in train.tolist()}:
            raise ValueError('step budget does not cover complementary groups')
        plans.append((held, order.view(steps, 16), actual))
    return plans


def calibrate(pack, seed, omit_sense, device, steps, progress):
    """Fit both event channels. Times include device work; counts include PAD."""
    start = perf_counter()
    if type(steps) is not int or steps < 1:
        raise ValueError('expected a positive step count')
    groups = pack['groups']
    gold = pack['train']['fields'].flatten(0, 1).long()
    if (len(groups) != len(gold) or
            digest(json.dumps(groups).encode()) != pack['manifest']['groups_digest']):
        raise ValueError('training group lineage mismatch')
    plans = _plans(groups, steps)
    predictions = {lang: torch.empty_like(gold) for lang in LANGS}
    trained = {}
    audit = dict(seed=seed, omit_sense=omit_sense, steps=steps, batch=16, rows=len(groups),
                 groups_digest=pack['manifest']['groups_digest'], folds=[])
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with sdpa_kernel(SDPBackend.MATH):
            for k, (held, order, actual) in enumerate(plans):
                begin = perf_counter()
                fitter = Fitter(pack, seed, omit_sense, device)
                for i, indices in enumerate(order, 1):
                    fitter.step(indices)
                    if i % 100 == 0:
                        progress()
                if torch.device(device).type == 'cuda':
                    torch.cuda.synchronize(device)
                fitted = perf_counter()
                fitter.predict(held, predictions, progress)
                end = perf_counter()
                del fitter
                trained[k] = actual
                audit['folds'].append(dict(fold=k, train_groups=len(actual),
                    train_rows=order.numel(), distinct_train_rows=order.unique().numel(),
                    order_digest=digest(order.numpy().tobytes()), held_rows=len(held),
                    held_groups=len({groups[i] for i in held.tolist()}),
                    fit_seconds=fitted-begin, predict_seconds=end-fitted))
                progress()
    finally:
        torch.set_deterministic_debug_mode(previous)

    result = {'audit': audit}
    for lang in LANGS:
        result[lang] = fit_noise(gold, predictions[lang], groups, trained, len(pack['labels']))
        counts = result[lang]['counts']
        total = counts.sum().item()
        audit[lang] = dict(counts=total, support=counts.sum(-1).count_nonzero().item(),
                           errors=total-counts.diagonal(dim1=1, dim2=2).sum().item())
    audit['seconds'] = perf_counter()-start
    return result
