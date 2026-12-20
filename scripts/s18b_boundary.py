"""Familiar-format training diagnostics only; no panel or checkpoint access."""
import torch
from tokenizers import Tokenizer

from .s18b_prepare import BOS, EOS, LANGS, decode_text
from .s18b_schema import END
from .s18b_system import MODULAR, argmax


def _fraction(matches):
    return matches.sum().item() / matches.numel()


@torch.inference_mode()
def diagnose(model, pack) -> dict[str, float]:
    """Score the last 256 training rows. Nonblank accuracy pools gold cells;
    grid, code, rule and text exactness count whole rows (including swaps).
    """
    if model.arm not in MODULAR or model.training or model.codec.table.device.type != 'cpu':
        raise ValueError('expected a modular CPU eval system')
    batch = {k: v[-16:].flatten(0, 1).long() for k, v in pack['train'].items()}
    fields, codes = batch['fields'], batch['codes']
    if len(fields) != 256 or model.labels != pack['labels']:
        raise ValueError('expected 16 complete batches with matching labels')
    tokenizer = Tokenizer.from_str(pack['tokenizer'])
    gold = [tuple(model.labels[i] for i in row if i > END) for row in codes.tolist()]
    codec = model.codec
    clean = argmax(model.parts['core'](codec.events(fields)))
    predicted = codec.unpack_answers(codec.answers(clean))
    scores = {'clean_core': _fraction(predicted.eq(codes).all(1))}
    answers = codec.answers(codes)
    for lang in LANGS:
        inputs = batch['passage_'+lang], batch['question_'+lang], lang
        normal = model.diagnose(*inputs)
        correct = normal['fields'].eq(fields)
        scores['grid_'+lang] = _fraction(correct.flatten(1).all(1))
        scores['nonblank_'+lang] = _fraction(correct[fields.gt(END)])
        for prefix, result in (('', normal), ('swapped_', model.diagnose(*inputs, swap=True))):
            scores[prefix+'core_'+lang] = _fraction(result['codes'].eq(codes).all(1))
            scores[prefix+'rule_'+lang] = sum(a == b for a, b in zip(result['rule'], gold, strict=True)) / len(gold)

        generated = model.parts['dec_'+lang].decode(answers, BOS, EOS)
        targets = batch['text_'+lang][:, 1:]
        scores['decoder_'+lang] = sum(
            decode_text(tokenizer, a) == decode_text(tokenizer, b)
            for a, b in zip(generated.tolist(), targets.tolist(), strict=True)
        ) / len(gold)
    return scores
