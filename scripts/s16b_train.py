"""One independent 16B encoder fit against precomputed structured slots."""
from copy import deepcopy
from dataclasses import replace

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import TextEncoder, Tokenizer
from trashpanda.cognition.objectives import alignment

WIDTHS = (64, 128, 256, 512)
LANGS = ('en', 'es')
PARENTS = (13100, 13101, 13102)


def make_encoder(width: int, tokenizer: Tokenizer, seed: int, device) -> TextEncoder:
    if width not in WIDTHS:
        raise ValueError('Unsupported 16B encoder width')
    cfg = resolve('latent-core-research', {'seed': seed, 'ffn_width': 4 * width})
    # The native path also constructs a learned adapter, even at 256 -> 256.
    replacement = width != cfg.wire.width
    if replacement:
        cfg = replace(cfg, replacement_width=width)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TextEncoder(cfg, tokenizer, replacement=replacement)
    return model.to(device=device, dtype=torch.float32)


def objective(model: TextEncoder, tokens: Tensor, target: Slots) -> Tensor:
    return encoder_loss(*model(tokens), target)


def encoder_loss(slots: Slots, logits: Tensor, target: Slots) -> Tensor:
    return alignment(slots, target).mean() + F.binary_cross_entropy_with_logits(logits, target.valid.float())


class Fit:
    def __init__(self, parent: int, lang: str, width: int, tokenizer: Tokenizer, device='cuda'):
        self.parent, self.lang, self.width = parent, lang, width
        self.key = f'{parent}-{lang}-{width}'
        self.seed = 1610000 + 100 * PARENTS.index(parent) + 10 * LANGS.index(lang) + WIDTHS.index(width)
        self.model = make_encoder(width, tokenizer, self.seed, device)
        gpu = torch.device(device).type == 'cuda'
        self.stream = torch.cuda.Stream(device=device) if gpu else None
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.0003, weight_decay=.01, fused=gpu)
        self.total = torch.zeros(2, device=device, dtype=torch.float32)

    def update(self, tokens: Tensor, target: Slots):
        """Run on the caller's current stream; inspect totals at cohort boundaries."""
        self.opt.zero_grad(set_to_none=True)
        loss = objective(self.model, tokens, target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=True)
        self.opt.step()
        self.total.add_(torch.stack((loss.detach(), norm)))

    def snapshot(self) -> dict:
        return deepcopy(dict(key=self.key, seed=self.seed, model=self.model.state_dict(),
                             optim=self.opt.state_dict(), total=self.total))

    def restore(self, state: dict):
        if (state['key'], state['seed']) != (self.key, self.seed):
            raise ValueError('Wrong encoder fit')
        self.model.load_state_dict(state['model'])
        self.opt.load_state_dict(deepcopy(state['optim']))
        self.opt.zero_grad(set_to_none=True)
        self.total.copy_(state['total'])

    def reset(self):
        fresh = make_encoder(self.width, self.model.tokenizer, self.seed, 'cpu')
        self.model.load_state_dict(fresh.state_dict())
        self.opt.zero_grad(set_to_none=True)
        self.opt.state.clear()
        self.total.zero_()


def counted_flops(model: TextEncoder, tokens: Tensor, target: Slots) -> int:
    """Count loss forward/backward on a disposable CPU encoder at the padded shape."""
    if model.embedding.weight.device.type != 'cpu':
        raise ValueError('FLOP counting requires a CPU encoder')
    model.train().zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        objective(model, tokens, target).backward()
    return int(counter.get_total_flops())
