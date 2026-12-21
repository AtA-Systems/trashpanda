"""One independent 16C decoder fit on frozen anchor answers."""
from dataclasses import replace

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from s16b_train import LANGS, PARENTS, WIDTHS, Fit as EncoderFit
from s16c_text import tokenizer
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Decoded, Slots
from trashpanda.cognition.language import TextDecoder
from trashpanda.cognition.objectives import language_loss


class StyledDecoder(TextDecoder):
    def decode(self, answer: Slots, style: str = 'N') -> list[Decoded]:
        vocab = self.tokenizer
        starts = {'N': vocab.BOS, 'C': vocab.ids['<C>'], 'R': vocab.ids['<R>']}
        if style not in starts:
            raise ValueError('Unknown decoder style')
        rows = self._decode(answer, starts[style], (vocab.PAD, *starts.values()))
        return [replace(row, text=row.text[:-2] + '.') if row.text.endswith(' .') else row
                for row in rows]


def make_decoder(width: int, lang: str, seed: int, device) -> StyledDecoder:
    if width not in WIDTHS:
        raise ValueError('Unsupported 16C decoder width')
    cfg = resolve('latent-core-research', {'seed': seed, 'ffn_width': 4 * width})
    replacement = width != cfg.wire.width
    if replacement:
        cfg = replace(cfg, replacement_width=width)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = StyledDecoder(cfg, tokenizer(lang), replacement=replacement)
    return model.to(device=device, dtype=torch.float32)


def objective(model: StyledDecoder, answer: Slots, tokens: Tensor) -> Tensor:
    """Fixed training batches only: the caller supplies prevalidated anchor slots."""
    if tokens.shape != (16, 9) or tokens.dtype != torch.long:
        raise ValueError('Expected long decoder tokens [16,9]')
    frozen = Slots(answer.values.detach(), answer.valid)
    logits = model._forward_checked(frozen, tokens[:, :-1])
    return language_loss(logits, tokens[:, 1:]).mean()


class Fit(EncoderFit):
    """Share the 16B snapshot and restore format, not the encoder recipe."""

    def __init__(self, parent: int, lang: str, width: int, device='cuda'):
        self.parent, self.lang, self.width = parent, lang, width
        self.key = f'{parent}-{lang}-{width}'
        self.seed = 1620000 + 100 * PARENTS.index(parent) + 10 * LANGS.index(lang) + WIDTHS.index(width)
        self.model = make_decoder(width, lang, self.seed, device)
        gpu = torch.device(device).type == 'cuda'
        self.stream = torch.cuda.Stream(device=device) if gpu else None
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.0003, weight_decay=.01, fused=gpu)
        self.total = torch.zeros(2, device=device, dtype=torch.float32)

    def update(self, answer: Slots, tokens: Tensor):
        self.opt.zero_grad(set_to_none=True)
        loss = objective(self.model, answer, tokens)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=True)
        self.opt.step()
        self.total.add_(torch.stack((loss.detach(), norm)))

    def reset(self):
        fresh = make_decoder(self.width, self.lang, self.seed, 'cpu')
        self.model.load_state_dict(fresh.state_dict())
        self.opt.zero_grad(set_to_none=True)
        self.opt.state.clear()
        self.total.zero_()


def counted_flops(model: StyledDecoder, answer: Slots, tokens: Tensor) -> int:
    """Count only loss forward/backward on a disposable CPU decoder."""
    if any(t.device.type != 'cpu' for t in (model.embedding.weight, answer.values, answer.valid, tokens)):
        raise ValueError('FLOP counting requires a CPU decoder and batch')
    answer = answer.checked(model.wire.answer_slots, model.wire.width, device=tokens.device)
    model.train().zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        objective(model, answer, tokens).backward()
    return int(counter.get_total_flops())
