"""Independent, location-only MS5E.W specialist. No source access or language weights."""
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .interfaces import Slots
from .lookup import Finish, Hit, Initial, Lookup, Miss, State


class Prediction(NamedTuple):
    action: Tensor                  # [B,2], Finish then Lookup
    positions: Tensor               # [B,2,64], object then color
    answer: Tensor                  # [B,5,V]
    ids: Tensor                     # [B,64], original field IDs including blanks


def decisions(pred: Prediction) -> list[Finish | Lookup]:
    """Sum pointer probabilities by ID in field order. Earliest occurrence wins ties."""
    action, positions, answer, ids = pred
    n = len(ids)
    if (ids.shape != (n,64) or action.shape != (n,2) or positions.shape != (n,2,64)
            or answer.ndim != 3 or answer.shape[:2] != (n,5) or ids.dtype != torch.long
            or not ((ids>=0) & (ids<answer.shape[-1])).all()):
        raise ValueError('malformed predictions')
    if not all(x.is_floating_point() and torch.isfinite(x).all() for x in pred[:3]):
        raise ValueError('nonfinite logits')
    # Decisions are discrete. Keep the logits themselves differentiable in forward().
    probs = positions.detach().softmax(-1).tolist()
    keys = ids.tolist()
    endings = answer.argmax(-1).tolist()
    result = []
    for i,call in enumerate(action.argmax(-1).tolist()):
        if not call:
            result.append(Finish(tuple(endings[i])))
            continue
        args = []
        for weights in probs[i]:
            mass = {}
            for key,p in zip(keys[i],weights,strict=True):
                mass[key] = mass.get(key,0.) + p
            args.append(max(mass,key=mass.get))
        result.append(Lookup(*args))
    return result


class ToolCore(nn.Module):
    """Read the original wire plus an explicit Initial, Hit or Miss per row."""
    def __init__(self, concepts: int = 118):
        super().__init__()
        if type(concepts) is not int or not 3 <= concepts <= 128:
            raise ValueError('concept inventory')
        self.concepts = concepts
        self.record = nn.Linear(7*128+1,96,bias=False)
        self.match = nn.Linear(64,96,bias=False)
        self.norm = nn.LayerNorm(96)
        self.kind = nn.Embedding(2,96)
        self.answers = nn.Embedding(5,96)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            96,4,192,dropout=0,activation='gelu',batch_first=True) for _ in range(2))
        self.output = nn.Linear(96,concepts)
        self.state_kind = nn.Embedding(3,96)
        self.payload = nn.Linear(257,96,bias=False)
        self.return_match = nn.Linear(24,96,bias=False)
        self.action = nn.Linear(96,2)
        self.pointers = nn.Linear(96,128)

    def forward(self, wire: Slots, states: list[State]) -> Prediction:
        x = wire.checked(32,256,device=self.record.weight.device,required=False).values
        n = len(x)
        valid = wire.valid.reshape(n,8,4)
        if len(states)!=n or not torch.equal(wire.values,x) or not (valid==valid[:,:,:1]).all():
            raise ValueError('partial mask, nonzero padding or state count')
        fields = x.reshape(n,8,8,128)
        if (not ((fields==0)|(fields==1)).all() or (fields.sum(-1)>1).any()
                or fields[...,0].any() or fields[...,self.concepts:].any()):
            raise ValueError('not a categorical wire')
        ids = fields.argmax(-1).masked_fill(~fields.any(-1),0)
        packed = []
        for state in states:
            if type(state) is Hit:
                triple = (state.object_id,state.color_id,state.room_id)
                if not all(type(i) is int and 2<=i<self.concepts for i in triple):
                    raise ValueError('invalid hit ID')
                packed.append((1,*triple))
            elif type(state) in (Initial,Miss):
                packed.append((0 if type(state) is Initial else 2,0,0,0))
            else:
                raise ValueError('unknown tool state')
        state_ids = ids.new_tensor(packed)
        payload = F.one_hot(state_ids[:,1:],128).to(x.dtype)
        payload = payload.masked_fill(state_ids[:,1:,None]==0,0)
        state_input = torch.cat((payload[:,0].sum(-1,keepdim=True),payload[:,1:].flatten(1)),1)
        state_token = self.norm(self.payload(state_input)) + self.state_kind(state_ids[:,0])
        # Theme identity is available only through equality and copying, never as a weight index.
        reduced = torch.cat((fields[:,:,:2].flatten(2),fields[:,:,2].sum(-1,keepdim=True),
                             fields[:,:,3:].flatten(2)),2)
        query = fields @ fields[:,-1:].transpose(-1,-2)
        returned = payload[:,None] @ fields.transpose(-1,-2)
        records = self.record(reduced)+self.match(query.flatten(2))+self.return_match(returned.flatten(2))
        kinds = torch.cat((self.kind.weight[:1].expand(7,-1),self.kind.weight[1:]))
        records = self.norm(records)+kinds
        tokens = torch.cat((records,state_token[:,None],self.answers.weight.expand(n,-1,-1)),1)
        pad = F.pad(~valid[:,:,0],(0,6),value=False)
        for block in self.blocks:
            tokens = block(tokens,src_key_padding_mask=pad)
        prompts = tokens[:,-5:]
        return Prediction(self.action(prompts[:,0]),self.pointers(prompts[:,0]).reshape(n,2,64),
                          self.output(prompts),ids.flatten(1))

    def predict(self, events: Slots, states: list[State]) -> Prediction:
        """Fixed 64-lane inference, including scalar requests. Never round logits."""
        n = len(states)
        if self.training or not 1<=n<=64 or n!=len(events.values) or n!=len(events.valid):
            raise ValueError('expected 1..64 evaluation lanes')
        if n<64:
            events = Slots(F.pad(events.values,(0,0,0,0,0,64-n)),F.pad(events.valid,(0,0,0,64-n)))
            states = [*states,*([Initial()]*(64-n))]
        result = self(events,states)
        return Prediction(*(v[:n] for v in result))

    def step(self, events: Slots, state: State) -> Finish | Lookup:
        return decisions(self.predict(events,[state]))[0]
