"""17B: paired-initialization character decoders for frozen oracle slots."""
import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from s16b_train import Fit as EncoderFit
from s17b_data import ALPHABET, ARMS, LANGS, render
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Decoded, Slots
from trashpanda.cognition.language import TextDecoder
from trashpanda.cognition.objectives import language_loss


class CharacterDecoder(TextDecoder):
    MAX_OUTPUT = 32

    def decode(self, answer: Slots) -> list[Decoded]:
        # TextDecoder joins tokens with one space. Every emitted non-EOS token
        # is one code point, so only odd positions are separators, even for ' '.
        return [Decoded(row.text[::2], row.exhausted) for row in super().decode(answer)]


class Characters:
    PAD, BOS, EOS = range(3)
    words = ('<pad>', '<bos>', '<eos>', *ALPHABET)
    ids = {word: i for i, word in enumerate(words)}

    def batch(self, texts: list[str]) -> Tensor:
        if not texts:
            raise ValueError('Empty character batch')
        rows = []
        for text in texts:
            if len(text) + 1 > CharacterDecoder.MAX_OUTPUT:
                raise ValueError('Answer exceeds 32 characters including EOS')
            try:
                row = [self.BOS, *(self.ids[c] for c in text), self.EOS]
            except KeyError as exc:
                raise ValueError(f'Unknown answer character: {exc}') from exc
            rows.append(row + [self.PAD] * (CharacterDecoder.MAX_OUTPUT + 1 - len(row)))
        return torch.tensor(rows, dtype=torch.long)


def tokens(examples, lang: str) -> Tensor:
    if lang not in LANGS:
        raise ValueError('Unknown answer language')
    return Characters().batch([render(example, lang) for example in examples])


def make_decoder(seed: int, device) -> CharacterDecoder:
    cfg = resolve('latent-core-research', {'seed': seed, 'replacement_width': 64, 'ffn_width': 256})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = CharacterDecoder(cfg, Characters(), replacement=True)
    return model.to(device=device, dtype=torch.float32)


def objective(model: CharacterDecoder, answer: Slots, tokens: Tensor) -> Tensor:
    """Like 16C, train on prevalidated answers without per-step device sync."""
    if tokens.shape != (32, 33) or tokens.dtype != torch.long:
        raise ValueError('Expected long decoder tokens [32,33]')
    frozen = Slots(answer.values.detach(), answer.valid)
    logits = model._forward_checked(frozen, tokens[:, :-1])
    return language_loss(logits, tokens[:, 1:]).mean()


class Fit(EncoderFit):
    """Use 16B snapshot/restore, with arm in place of width in the fit key."""

    def __init__(self, start: int, lang: str, arm: str, device='cuda'):
        if type(start) is not int or start not in range(3) or lang not in LANGS or arm not in ARMS:
            raise ValueError('Invalid 17B fit')
        self.parent, self.lang, self.width, self.arm = start, lang, arm, arm
        self.key = f'{start}-{lang}-{arm}'
        self.seed = 1702000 + 10 * start + LANGS.index(lang)
        self.model = make_decoder(self.seed, device)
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
        fresh = make_decoder(self.seed, 'cpu')
        self.model.load_state_dict(fresh.state_dict())
        self.opt.zero_grad(set_to_none=True)
        self.opt.state.clear()
        self.total.zero_()


def counted_flops(model: CharacterDecoder, answer: Slots, tokens: Tensor) -> int:
    """Count loss forward/backward on a disposable CPU decoder."""
    if any(t.device.type != 'cpu' for t in (model.embedding.weight, answer.values, answer.valid, tokens)):
        raise ValueError('FLOP counting requires a CPU decoder and batch')
    answer = answer.checked(model.wire.answer_slots, model.wire.width, device=tokens.device)
    model.train().zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        objective(model, answer, tokens).backward()
    return int(counter.get_total_flops())
