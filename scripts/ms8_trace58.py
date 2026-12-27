"""Greedy traces and a teacher-forced screen for the stock ms8_small FP32 model."""

from dataclasses import dataclass

import torch


def inputs(tok, prompts: list[str]) -> list[list[int]]:
    if not prompts:
        return []
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    return tok(texts, padding=False, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def generate(model, tok, prompts: list[str]) -> list[list[int]]:
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    device = next(model.parameters()).device
    rows = inputs(tok, prompts)
    answers = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        width = max(map(len, batch))
        ids = torch.tensor(
            [[tok.pad_token_id] * (width - len(row)) + row for row in batch],
            device=device,
        )
        lengths = torch.tensor(list(map(len, batch)), device=device)
        mask = torch.arange(width, device=device) >= width - lengths[:, None]
        output = model.generate(
            input_ids=ids,
            attention_mask=mask.long(),
            max_new_tokens=512,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_k=None,
            top_p=None,
        )
        for row in output[:, width:].tolist():
            if tok.eos_token_id in row:
                row = row[: row.index(tok.eos_token_id) + 1]
            answers.append(row)
    return answers


@dataclass
class _Batch:
    ids: torch.Tensor
    mask: torch.Tensor
    positions: torch.Tensor
    predictors: torch.Tensor
    answers: torch.Tensor

    @classmethod
    def build(cls, rows, device):
        # Right padding keeps real RoPE positions zero-based. Include the final
        # token for activation statistics, but never score its outgoing logit.
        width = max(len(x) + len(y) for x, y in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        predictors = []
        answers = []
        for i, (x, y) in enumerate(rows):
            end = len(x) + len(y)
            ids[i, :end] = torch.tensor(x + y)
            mask[i, :end] = 1
            offset = i * width + len(x) - 1
            predictors.extend(range(offset, offset + len(y)))
            answers.extend(y)
        return cls(
            ids.to(device),
            mask.to(device),
            (mask.cumsum(1) - 1).masked_fill(mask == 0, 0).to(device),
            torch.tensor(predictors, device=device),
            torch.tensor(answers, device=device),
        )


class Replay:
    """Fixed batches; calibration changes only the screen, never the trace."""

    def __init__(self, model, input_ids, answers):
        self.model = model.eval()
        device = next(model.parameters()).device
        rows = list(zip(input_ids, answers, strict=True))
        if not rows or any(not x or not y for x, y in rows):
            raise ValueError("empty prompt or completion")
        rows.sort(key=lambda row: len(row[0]) + len(row[1]))
        self._batches = [
            _Batch.build(rows[i : i + 4], device) for i in range(0, len(rows), 4)
        ]
        self._targets = [b.answers for b in self._batches]
        self._order = list(range(len(self._batches)))

    def _hidden(self, batch):
        return self.model.model(
            input_ids=batch.ids,
            attention_mask=batch.mask,
            position_ids=batch.positions,
            use_cache=False,
        ).last_hidden_state

    def _predict(self, batch):
        hidden = self._hidden(batch).flatten(0, 1).index_select(0, batch.predictors)
        # Bound FP32 vocab logits to ~75 MiB at a time, independent of prompt length.
        return torch.cat([self.model.lm_head(h).argmax(-1) for h in hidden.split(128)])

    @torch.inference_mode()
    def calibrate(self) -> int:
        """Count drift from KV generation on original prefixes. Not validation."""
        targets = [self._predict(b) for b in self._batches]
        drift = sum(
            (t != b.answers).sum().item() for t, b in zip(targets, self._batches)
        )
        self._targets = targets
        return drift

    @torch.inference_mode()
    def check(self) -> tuple[bool, int]:
        processed = 0
        for rank, i in enumerate(self._order):
            batch = self._batches[i]
            processed += len(batch.ids)
            if not torch.equal(self._predict(batch), self._targets[i]):
                self._order.insert(0, self._order.pop(rank))
                return False, processed
        return True, processed

    @torch.inference_mode()
    def activity(self) -> dict[str, torch.Tensor]:
        """Wanda input RMS over all real prompt and completion tokens."""
        suffixes = tuple(f".mlp.{p}_proj.weight" for p in ("gate", "up", "down"))
        sums = {}
        handles = []

        def hook(name):
            def accumulate(module, args):
                x = args[0].float()
                sums[name].add_((x.square() * mask).sum((0, 1)))

            return accumulate

        count = 0
        try:
            for name, weight in self.model.named_parameters():
                if name.endswith(suffixes):
                    module = self.model.get_submodule(name.removesuffix(".weight"))
                    sums[name] = weight.new_zeros(weight.shape[1], dtype=torch.float32)
                    handles.append(module.register_forward_pre_hook(hook(name)))
            for batch in self._batches:
                mask = batch.mask.unsqueeze(-1).float()
                count += batch.mask.sum()
                self._hidden(batch)
        finally:
            for handle in handles:
                handle.remove()
        return {name: (s / count).sqrt().cpu() for name, s in sums.items()}
