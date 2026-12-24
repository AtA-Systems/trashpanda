"""Offline, frozen CPU readers for the MS6 citation example. Never fetch code or weights."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

from .readers import NoAnswer, Quote

SUPPORTS_NO_ANSWER = {"minilm": True, "densephrases": False}

# Only the files opened here, checked against the S2D/S2I release manifests in tests.
PINS = {
    "minilm": {
        "config.json": "688d980e03e028843d378fb3bf9919dc4b677b24e2a6ef37c97815d5c056151b",
        "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        "model.safetensors": "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6",
    },
    "densephrases": {
        "config.json": "84b0a46434ca29bd723477195d2b1f854b0e49361ce4247f7218096f5f41cf89",
        "vocab.txt": "eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02",
        "pytorch_model.bin": "804aaf10502183c1544372b4695c0a06498e23aba775e46f93e68e4e51373fe4",
    },
}


def _span(passage, offsets, start, end, limit, null=None):
    """Decode using the selected token positions, even if the string occurs twice."""
    if not offsets or not len(offsets) == len(start) == len(end):
        raise ValueError("Missing or inconsistent span candidates")
    if not all(map(math.isfinite, [*start, *end])) or (
        null is not None and not math.isfinite(null)
    ):
        raise ValueError("Non-finite span logits")
    score, i, j = max(
        (start[i] + end[j], -i, -j)
        for i in range(len(offsets))
        for j in range(i, min(i + limit, len(offsets)))
    )
    if null is not None and null >= score:
        return NoAnswer()
    a, b = offsets[-i][0], offsets[-j][1]
    return Quote(passage[a:b], a, b)


def _tokens(tok, text, second=None):
    if not text.strip() or (second is not None and not second.strip()):
        raise ValueError("Empty input")
    batch = tok(
        text, second, return_offsets_mapping=True, return_tensors="pt", truncation=False
    )
    if batch.input_ids.size(1) > 512:
        raise ValueError("Reader input exceeds 512 tokens; refusing to truncate")
    offsets = batch.pop("offset_mapping")[0].tolist()
    sequence = int(second is not None)
    keep = [
        i
        for i, (s, (a, b)) in enumerate(zip(batch.sequence_ids(), offsets, strict=True))
        if s == sequence and a < b
    ]
    if not keep:
        raise ValueError("Empty token sequence")
    return batch, keep, [offsets[i] for i in keep]


class _MiniLM:
    reader_id = "minilm"
    cache_bytes = 0

    @property
    def supports_no_answer(self):
        return SUPPORTS_NO_ANSWER[self.reader_id]

    def __init__(self, tok, model):
        self.tok, self.model = tok, model

    @torch.inference_mode()
    def answer(self, passage: str, question: str) -> Quote | NoAnswer:
        batch, keep, offsets = _tokens(self.tok, question, passage)
        output = self.model(**batch)
        start, end = output.start_logits[0], output.end_logits[0]
        return _span(
            passage,
            offsets,
            start[keep].tolist(),
            end[keep].tolist(),
            30,
            null=start[0].item() + end[0].item(),
        )


class _DensePhrases:
    reader_id = "densephrases"

    @property
    def supports_no_answer(self):
        return SUPPORTS_NO_ANSWER[self.reader_id]

    def __init__(self, tok, phrase, start, end):
        self.tok, self.phrase, self.start, self.end = tok, phrase, start, end
        self._cache = None

    @property
    def cache_bytes(self):
        """FP32 passage tensor payload, excluding text, offsets and Python objects."""
        if self._cache is None:
            return 0
        h = self._cache[1]
        return h.numel() * h.element_size()

    @torch.inference_mode()
    def answer(self, passage: str, question: str) -> Quote:
        entry = self._cache
        if entry is None or entry[0] != passage:
            batch, keep, offsets = _tokens(self.tok, passage)
            hidden = self.phrase(**batch).last_hidden_state[0, keep]
            self._cache = entry = passage, hidden, offsets
        _, hidden, offsets = entry
        query, _, _ = _tokens(self.tok, question.removesuffix("?"))
        start = self.start(**query).last_hidden_state[0, 0]
        end = self.end(**query).last_hidden_state[0, 0]
        return _span(
            passage, offsets, (hidden @ start).tolist(), (hidden @ end).tolist(), 10
        )


def load_reader(reader_id: str, models: str | Path) -> _MiniLM | _DensePhrases:
    """Load a single pinned reader from models/<reader_id>/; verify before deserialization."""
    if reader_id not in PINS:
        raise ValueError(f"Unknown reader: {reader_id}")
    root = Path(models) / reader_id
    for filename, expected in PINS[reader_id].items():
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong {reader_id} file: {filename}")

    from transformers import (
        BertConfig,
        BertForQuestionAnswering,
        BertModel,
        BertTokenizerFast,
    )
    from transformers import __version__ as transformers_version

    mini = reader_id == "minilm"
    config = BertConfig.from_json_file(str(root / "config.json"))
    config._attn_implementation = "eager"
    # Transformers 5 renamed the WordPiece path argument.
    arg = "vocab_file" if transformers_version.startswith("4.") else "vocab"
    tok = BertTokenizerFast(do_lower_case=mini, **{arg: str(root / "vocab.txt")})
    if not tok.is_fast or len(tok) != config.vocab_size:
        raise ValueError("Incompatible tokenizer")
    if mini:
        from safetensors.torch import load_file

        weights = load_file(root / "model.safetensors", device="cpu")
        # The released checkpoint includes an unused BERT pooler, not part of the QA head.
        for key in ("weight", "bias"):
            del weights[f"bert.pooler.dense.{key}"]
        model = BertForQuestionAnswering(config)
        model.load_state_dict(weights, strict=True)
        return _MiniLM(tok, model.eval().requires_grad_(False))

    state = torch.load(
        root / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True
    )

    def encoder(prefix):
        model = BertModel(config)
        weights = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    return _DensePhrases(
        tok,
        encoder("phrase_encoder."),
        encoder("query_start_encoder."),
        encoder("query_end_encoder."),
    )
