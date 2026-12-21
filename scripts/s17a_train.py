"""Independent encoder and bilingual reference fits for synthetic exploratory 17A."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

import s16b_train
from s16b_text import vocab
import s16c_text
from trashpanda.cognition.interfaces import Decoded, Slots
from trashpanda.cognition.language import Tokenizer

LANGS = ('en', 'es')
ARMS = ('limited', 'diverse')
MODULES = (*LANGS, 'control')
_LOCAL = {lang: Tokenizer(vocab(lang)) for lang in LANGS}


def _union(en, es):
    return Tokenizer([*en[:4], '<en>', '<es>', *sorted(set(en[4:]) | set(es[4:]))])


SOURCE = _union(*(tok.words for tok in _LOCAL.values()))
TARGET = _union(*(s16c_text.tokenizer(lang).words for lang in LANGS))


def input_tokens(texts, lang, control: bool) -> Tensor:
    if lang not in LANGS:
        raise ValueError('Invalid source language')
    local = _LOCAL[lang]
    rows = []
    for text in texts:
        words = text.split()
        if not words or any(local.ids.get(w, local.UNK) <= local.UNK for w in words):
            raise ValueError('Empty input or unknown/reserved source token')
        if len(words) + 2 > local.MAX_LENGTH:
            raise ValueError('Source exceeds 96 tokens including BOS/EOS')
        tok = SOURCE if control else local
        row = [tok.BOS]
        if control:
            row.append(tok.ids[f'<{lang}>'])
        rows.append([*row, *(tok.ids[w] for w in words), tok.EOS])
    if not rows:
        raise ValueError('Empty source batch')
    length = max(map(len, rows))
    return torch.tensor([r + [Tokenizer.PAD] * (length - len(r)) for r in rows], dtype=torch.long)


def output_tokens(examples) -> Tensor:
    rows = []
    for lang, symbol in examples:
        sentence = s16c_text.render(lang, 'N', symbol)
        words = [*sentence[:-1].split(), '.']
        row = [TARGET.ids[f'<{lang}>'], *(TARGET.ids[w] for w in words), TARGET.EOS]
        if len(row) > 9:
            raise ValueError('Target exceeds eight predictions')
        rows.append(row + [TARGET.PAD] * (9 - len(row)))
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 9)


class Control(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Embedding(len(SOURCE.words), 160, padding_idx=SOURCE.PAD)
        self.target = nn.Embedding(len(TARGET.words), 160, padding_idx=TARGET.PAD)
        self.src_positions = nn.Parameter(torch.randn(97, 160) * .02)
        self.tgt_positions = nn.Parameter(torch.randn(8, 160) * .02)
        self.transformer = nn.Transformer(d_model=160, nhead=4, num_encoder_layers=4,
                                          num_decoder_layers=3, dim_feedforward=640,
                                          dropout=0., activation='relu', batch_first=True, norm_first=True)
        self.output = nn.Linear(160, len(TARGET.words))
        if sum(p.numel() for p in self.parameters()) != 2_523_568:
            raise ValueError('Unexpected 17A control parameter count')

    def _encode(self, inputs):
        pad = inputs == SOURCE.PAD
        x = self.source(inputs) + self.src_positions[:inputs.shape[1]]
        return self.transformer.encoder(x, src_key_padding_mask=pad), pad

    def _logits(self, memory, pad, prefix):
        n = prefix.shape[1]
        causal = torch.ones((n, n), dtype=torch.bool, device=prefix.device).triu(1)
        y = self.target(prefix) + self.tgt_positions[:n]
        hidden = self.transformer.decoder(y, memory, tgt_mask=causal, memory_key_padding_mask=pad)
        return self.output(hidden)

    def forward(self, inputs, prefix):
        return self._logits(*self._encode(inputs), prefix)

    @torch.no_grad()
    def decode(self, inputs) -> dict[str, list[Decoded]]:
        memory, pad = self._encode(inputs)
        starts = {lang: TARGET.ids[f'<{lang}>'] for lang in LANGS}
        suppress = [TARGET.PAD, TARGET.BOS, TARGET.UNK, *starts.values(), TARGET.ids['<C>'], TARGET.ids['<R>']]
        outputs = {}
        for lang, start in starts.items():
            prefix = inputs.new_full((len(inputs), 1), start)
            for _ in range(8):
                logits = self._logits(memory, pad, prefix)[:, -1]
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite control output')
                logits[:, suppress] = -torch.inf
                prefix = torch.cat((prefix, logits.argmax(-1, keepdim=True)), dim=1)
                if (prefix == TARGET.EOS).any(1).all():
                    break
            rows = []
            for row in prefix[:, 1:].tolist():
                end = row.index(TARGET.EOS) if TARGET.EOS in row else len(row)
                text = ' '.join(TARGET.words[i] for i in row[:end])
                if text.endswith(' .'):
                    text = text[:-2] + '.'
                rows.append(Decoded(text, end == len(row)))
            outputs[lang] = rows
        return outputs


def make_model(module, seed, device):
    if module in LANGS:
        return s16b_train.make_encoder(128, _LOCAL[module], seed, device)
    if module != 'control':
        raise ValueError('Invalid 17A module')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Control()
    return model.to(device=device, dtype=torch.float32)


def objective(model, inputs: Tensor, targets: Slots | Tensor):
    if not isinstance(model, Control):
        return s16b_train.objective(model, inputs, targets)
    if not isinstance(targets, Tensor) or targets.shape != (len(inputs), 9) or targets.dtype != torch.long:
        raise ValueError('Expected long control tokens [B,9]')
    logits = model(inputs, targets[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), targets[:, 1:].reshape(-1), ignore_index=TARGET.PAD)


class Fit(s16b_train.Fit):
    def __init__(self, start: int, module: str, arm: str, device='cuda'):
        if type(start) is not int or start not in range(3) or module not in MODULES or arm not in ARMS:
            raise ValueError('Invalid 17A fit')
        self.parent, self.lang, self.width = 13100 + start, module, arm
        self.arm = arm
        self.key = f'{start}-{module}-{arm}'
        self.seed = 1701000 + 10 * start + MODULES.index(module)
        self.model = make_model(module, self.seed, device)
        gpu = torch.device(device).type == 'cuda'
        self.stream = torch.cuda.Stream(device=device) if gpu else None
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.0003, weight_decay=.01, fused=gpu)
        self.total = torch.zeros(2, device=device, dtype=torch.float32)

    def update(self, inputs, targets):
        self.opt.zero_grad(set_to_none=True)
        loss = objective(self.model, inputs, targets)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=True)
        self.opt.step()
        self.total.add_(torch.stack((loss.detach(), norm)))

    def reset(self):
        self.model.load_state_dict(make_model(self.lang, self.seed, 'cpu').state_dict())
        self.opt.zero_grad(set_to_none=True)
        self.opt.state.clear()
        self.total.zero_()


def counted_flops(model, inputs, targets) -> int:
    """16B forward/backward convention on a disposable CPU model."""
    if next(model.parameters()).device.type != 'cpu':
        raise ValueError('FLOP counting requires a CPU model')
    model.train().zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        objective(model, inputs, targets).backward()
    return int(counter.get_total_flops())
