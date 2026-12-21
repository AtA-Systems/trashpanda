"""17D: independently trained sentence encoders, evidence pool and response decoders.

The categorical payload convention is local to the reader. Only slot geometry is
shared with MS3. The core sees neither words nor a resolved target fact index.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import TextDecoder
from trashpanda.cognition.objectives import language_loss
from s16b_train import Fit as CheckpointFit
from s17d_text import source_tokenizer, output_tokenizer

MODULES = ('enc_en','enc_es','core','dec_en','dec_es')


def fields(examples):
    return torch.tensor([[*facts, (*query,-1)] for facts,query,_ in examples], dtype=torch.long)


def input_wire(labels):
    """One slot per sentence and one for the query. Never transmit a query room."""
    obj, color, room = labels.unbind(-1)
    rooms = F.pad(F.one_hot(room[:, :3], 8), (0,0,0,1))
    values = torch.cat((F.one_hot(obj,128), F.one_hot(color,8), rooms), -1).float()
    return Slots(F.pad(values,(0,112,0,28)),
                 (torch.arange(32,device=labels.device) < 4).expand(len(obj),-1))


def answer_wire(codes):
    values = F.pad(F.one_hot(codes,10).float() * 16, (0,246))
    return Slots(F.pad(values[:,None],(0,0,0,31)),
                 (torch.arange(32,device=codes.device)==0).expand(len(codes),-1))


def evidence(wire):
    x = wire.values[:, :4]
    eq = x[:, :3, :136]*x[:, 3:, :136]
    return torch.stack((eq[..., :128].sum(-1),eq[...,128:].sum(-1)), -1), x[:, :3, 136:144]


def rule(wire):
    match, rooms = evidence(wire)
    present = (rooms * match.prod(-1,keepdim=True)).amax(1)
    n = present.sum(1)
    return torch.where(n == 0, 8, torch.where(n > 1, 9, present.argmax(1)))


class Evidence(nn.Module):
    """Learn a query-scoped weight and decide among rooms, absence and conflict."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Sequential(nn.Linear(2,32), nn.GELU(), nn.Linear(32,1))
        self.read = nn.Sequential(nn.Linear(8,128), nn.GELU(), nn.Linear(128,10))

    def forward(self, wire):
        match, rooms = evidence(wire)
        return self.read((self.weight(match)*rooms).sum(1))


class Reader(nn.Module):
    def __init__(self, lang):
        super().__init__()
        self.embedding = nn.Embedding(len(source_tokenizer(lang).words),128,padding_idx=0)
        self.positions = nn.Parameter(torch.randn(24,128)*.02)
        self.block = nn.TransformerEncoderLayer(128,4,512,dropout=0.,norm_first=True,batch_first=True)
        self.features = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,144))

    def forward(self, tokens):
        flat = tokens.flatten(0,1)
        h = self.block(self.embedding(flat)+self.positions,src_key_padding_mask=flat.eq(0))
        logits = self.features(h[:,0]).reshape(len(tokens),4,144)
        return logits.split([128,8,8],dim=-1)

    def encode(self, tokens):
        logits = self(tokens)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError('nonfinite sentence logits')
        return input_wire(torch.stack([x.argmax(-1) for x in logits],dim=-1))


def make(module, seed, device):
    if module not in MODULES:
        raise ValueError('unknown module')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if module == 'core':
            model = Evidence()
        elif module.startswith('enc'):
            model = Reader(module[-2:])
        else:
            cfg = resolve('latent-core-research',{'seed':seed,'replacement_width':64,'ffn_width':256})
            model = TextDecoder(cfg,output_tokenizer(module[-2:]),replacement=True)
    return model.to(device=device,dtype=torch.float32)


def objective(module, model, batch):
    if module == 'core':
        return F.cross_entropy(model(input_wire(batch['fields'])),batch['codes'])
    if module.startswith('enc'):
        heads = model(batch[module])
        # Flatten rows to avoid CUDA spatial NLL reduction under deterministic mode.
        return sum(F.cross_entropy(x.flatten(0,1),y.reshape(-1),ignore_index=-1)
                   for x,y in zip(heads,batch['fields'].unbind(-1),strict=True))/3
    target = batch[module]
    logits = model._forward_checked(answer_wire(batch['codes']),target[:,:-1])
    return language_loss(logits,target[:,1:]).mean()


def counted_flops(module,batch):
    model = make(module,0,'cpu')
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        objective(module,model,batch).backward()
    return int(counter.get_total_flops())


class Fit(CheckpointFit):
    def __init__(self, start, module, device='cuda'):
        self.key = f'{start}-{module}'
        self.module = module
        self.seed = 1704000 + 10*start + MODULES.index(module)
        self.model = make(module,self.seed,device)
        gpu = torch.device(device).type == 'cuda'
        self.stream = torch.cuda.Stream(device=device) if gpu else None
        self.opt = torch.optim.AdamW(self.model.parameters(),lr=.0003,weight_decay=.01,fused=gpu)
        self.total = torch.zeros(2,device=device)

    def update(self,batch):
        self.opt.zero_grad(set_to_none=True)
        loss = objective(self.module,self.model,batch)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(),1.,foreach=True)
        self.opt.step()
        self.total.add_(torch.stack((loss.detach(),norm)))

    def reset(self):
        self.model.load_state_dict(make(self.module,self.seed,'cpu').state_dict())
        self.opt.zero_grad(set_to_none=True)
        self.opt.state.clear()
        self.total.zero_()
