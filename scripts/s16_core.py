"""16A FP32 core path. Validate fixed-shape inputs before graph capture."""
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Anchor
from trashpanda.cognition.model import Core
from trashpanda.cognition.objectives import alignment, masked_mean
from trashpanda.cognition.tasks import ANSWERS


def make_core(width: int, seed: int, device) -> tuple[Core, nn.Linear]:
    if width not in (64, 128, 256, 512, 1024):
        raise ValueError('Unsupported 16A core width')
    cfg = resolve('latent-core-research', {'seed': seed})
    replacement = width != cfg.internal_width
    if replacement:
        cfg = replace(cfg, replacement_width=width, ffn_width=4 * width)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        core = Core(cfg, replacement=replacement)
        head = nn.Linear(width, len(ANSWERS))
    return core.to(device=device, dtype=torch.float32), head.to(device=device, dtype=torch.float32)


def run_core(core: Core, slots: Slots) -> tuple[Slots, Tensor, Tensor]:
    """Fixed-depth Core.step without host validation or adaptive control flow."""
    state = core.initialize(slots)
    batch = state.shape[0]
    wire = core.wire
    n = wire.top_k * wire.memory_slots
    # Keep the masked memory positions and adapters in the attention and grad graph.
    inputs = slots.values.masked_fill(~slots.valid.unsqueeze(-1), 0)
    memory = inputs.new_zeros(batch, n, wire.width)
    context = torch.cat((core.input_adapter(inputs) + core.input_positions,
                         core.memory_adapter(memory) + core.memory_positions), dim=1)
    valid = torch.cat((slots.valid, slots.valid.new_zeros(batch, n)), dim=1)
    pooled = []
    for _ in range(8):
        state = core.block(state, context, valid)
        pooled.append(state.mean(1))
    first_read = core.read_head(pooled[0]).squeeze(-1).sigmoid()
    queries = core.answer_queries.expand(batch, -1, -1)
    values = core.answer_adapter(core.answer_pool(queries, state, state, need_weights=False)[0])
    answer = Slots(values, slots.valid.new_ones(values.shape[:2])).normalized()
    return answer, torch.stack(pooled, dim=1), first_read


def loss(core: Core, head: nn.Module, anchor: Anchor, slots: Slots, gold: Tensor, states: Tensor) -> Tensor:
    """Mean core objective with no oracle reads and -1 for missing state labels."""
    answer, pooled, first_read = run_core(core, slots)
    task = F.cross_entropy(anchor.classify(answer), gold, reduction='none')
    logits = torch.stack([head(step) for step in pooled.unbind(1)], dim=1)
    supervise = F.cross_entropy(logits.transpose(1, 2), states.clamp_min(0), reduction='none')
    read = F.binary_cross_entropy(first_read, torch.zeros_like(first_read), reduction='none')
    return (task + alignment(answer, anchor.answers(gold)) + masked_mean(supervise, states != -1) + read).mean()
