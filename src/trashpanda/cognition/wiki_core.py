"""Wikipedia passage selection with a TinyBERT pair encoder and a set scorer."""

from collections.abc import Iterator, Mapping

import torch
from torch import Tensor, nn


def _layers(width: int, heads: int, intermediate: int) -> nn.ModuleList:
    return nn.ModuleList(
        nn.TransformerEncoderLayer(
            width,
            heads,
            intermediate,
            activation="gelu",
            layer_norm_eps=1e-12,
            dropout=0.1,
            batch_first=True,
        )
        for _ in range(2)
    )


def _initialize(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.MultiheadAttention):
        nn.init.normal_(module.in_proj_weight, std=0.02)
        nn.init.zeros_(module.in_proj_bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)
        if module.padding_idx is not None:
            nn.init.zeros_(module.weight[module.padding_idx])


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.words = nn.Embedding(30522, 128, padding_idx=0)
        self.positions = nn.Embedding(512, 128)
        self.segment = nn.Embedding(2, 128)
        self.norm = nn.LayerNorm(128, eps=1e-12)
        self.dropout = nn.Dropout(0.1)
        self.match = _layers(128, 2, 512)

    def forward(self, ids: Tensor, types: Tensor, padding: Tensor) -> Tensor:
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.words(ids) + self.segment(types) + self.positions(pos)
        x = self.dropout(self.norm(x))
        for layer in self.match:
            x = layer(x, src_key_padding_mask=padding)
        return x[:, 0]


class WikiCore(nn.Module):
    """Score one local passage plus SEARCH or five remote slots plus DECLINE."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Backbone()
        self.project = nn.Linear(144, 192)
        self.action = nn.Parameter(torch.empty(2, 192))
        self.choose = _layers(192, 4, 384)
        self.score = nn.Linear(192, 1)
        self.apply(_initialize)
        nn.init.normal_(self.action, std=0.02)

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Parameters for the lower learning rate, including embeddings."""
        return self.backbone.parameters()

    def forward(self, ids: Tensor, types: Tensor, features: Tensor) -> Tensor:
        """Map [B,K,L] IDs and segments and [B,K,16] features to [B,K+1] logits.

        Zero token IDs are padding. All-zero slots are unavailable (-inf logit).
        """
        batch, k, length = ids.shape
        if k not in (1, 5) or not 1 <= length <= 512 or types.shape != ids.shape:
            raise ValueError("expected matching [B,1|5,1..512] ids and types")
        if features.shape != (batch, k, 16):
            raise ValueError("expected [B,K,16] features")

        ids = ids.flatten(0, 1)
        padding = ids.eq(0)
        empty = padding.all(dim=1, keepdim=True)
        # Avoid fully masked attention rows; exclude these slots at set level.
        cls = self.backbone(ids, types.flatten(0, 1), padding & ~empty)
        x = self.project(torch.cat((cls.reshape(batch, k, 128), features), dim=-1))
        action = self.action[int(k == 5)].to(x.dtype).expand(batch, 1, -1)
        x = torch.cat((x, action), dim=1)
        mask = nn.functional.pad(empty.reshape(batch, k), (0, 1), value=False)
        for layer in self.choose:
            x = layer(x, src_key_padding_mask=mask)
        return self.score(x).squeeze(-1).masked_fill(mask, -torch.inf)

    def load_ranker(self, state: Mapping[str, Tensor]) -> None:
        """Import only the TinyBERT backbone from a HF sequence classifier."""
        source = dict(state)
        for key in (
            "bert.embeddings.position_ids",
            "bert.pooler.dense.weight",
            "bert.pooler.dense.bias",
            "classifier.weight",
            "classifier.bias",
        ):
            source.pop(key, None)

        target = self.backbone.state_dict()
        mapped = {}

        def transfer(dst: str, *keys: str) -> None:
            parts = []
            shape = target[dst].shape
            expected = (shape[0] // len(keys), *shape[1:])
            for key in keys:
                if key not in source:
                    raise ValueError(f"missing ranker key: {key}")
                tensor = source.pop(key)
                if tensor.shape != expected:
                    raise ValueError(f"wrong shape for {key}: expected {expected}")
                parts.append(tensor)
            mapped[dst] = parts[0] if len(parts) == 1 else torch.cat(parts)

        transfer("words.weight", "bert.embeddings.word_embeddings.weight")
        transfer("positions.weight", "bert.embeddings.position_embeddings.weight")
        transfer("segment.weight", "bert.embeddings.token_type_embeddings.weight")
        for suffix in ("weight", "bias"):
            transfer(f"norm.{suffix}", f"bert.embeddings.LayerNorm.{suffix}")
            for i in range(len(self.backbone.match)):
                src = f"bert.encoder.layer.{i}"
                dst = f"match.{i}"
                transfer(
                    f"{dst}.self_attn.in_proj_{suffix}",
                    *(
                        f"{src}.attention.self.{qkv}.{suffix}"
                        for qkv in ("query", "key", "value")
                    ),
                )
                for native, hf in (
                    ("self_attn.out_proj", "attention.output.dense"),
                    ("norm1", "attention.output.LayerNorm"),
                    ("linear1", "intermediate.dense"),
                    ("linear2", "output.dense"),
                    ("norm2", "output.LayerNorm"),
                ):
                    transfer(f"{dst}.{native}.{suffix}", f"{src}.{hf}.{suffix}")
        if source:
            raise ValueError(f"unexpected ranker keys: {sorted(source)}")
        self.backbone.load_state_dict(mapped, strict=True)
