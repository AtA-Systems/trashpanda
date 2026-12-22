"""Scalar 18B language binding for one installed step function. No task policy."""
import torch

from trashpanda.cognition.lookup import Domain, Hit, Initial, answer_payload, execute
from .s18_frames import COLORS, OBJECTS, ROOMS
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_text
from .s18b_system import argmax, predict_fields


def domain(labels):
    return Domain(*(frozenset(labels.index(x) for x, _ in bank) for bank in (OBJECTS, COLORS, ROOMS)),
                  len(labels))


def inputs(tok, passage, question, lang):
    if lang not in LANGS:
        raise ValueError('unknown input language')

    def tokens(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('expected nonempty text')
        return encode_text(tok, text)
    return dict(passage=None if passage is None else tokens(passage), question=tokens(question))


def wire_hash(wire):
    return dict(values=digest(wire.values.contiguous().numpy().tobytes()),
                valid=digest(wire.valid.contiguous().numpy().tobytes()))


def encode(system, ids, lang):
    enc = system.parts['enc_'+lang]
    question = torch.tensor([ids['question']])
    if ids['passage'] is None:
        q = argmax(enc(question, True))
        fields = q.new_zeros((1, 8, 8))
        fields[:, -1:] = q
    else:
        fields = argmax(predict_fields(enc, torch.tensor([ids['passage']]), question))
    return system.codec.events(fields)


def terminal(system, wire):
    bad = ~wire.valid.any(dim=1, keepdim=True)
    return {lang: system.parts['dec_'+lang].decode(wire, BOS, EOS).masked_fill(bad, 0)[0].tolist()
            for lang in LANGS}


@torch.inference_mode()
def run(system, tok, step, source, passage, question, lang):
    """Source is a versioned callable. A failed transport never produces a fallback answer."""
    ids = inputs(tok, passage, question, lang)
    events = encode(system, ids, lang)
    trace = dict(tokens=ids, grid=system.codec.unpack_events(events)[0].tolist(), event=wire_hash(events),
                 steps=[], dispatches=[], version=source.version, answer=None, outputs=None)

    def observed(wire, state):
        if isinstance(state, Initial):
            incoming = dict(kind='initial')
        elif isinstance(state, Hit):
            incoming = dict(kind='hit', object=state.object_id, color=state.color_id, room=state.room_id)
        else:
            incoming = dict(kind='miss')
        trace['steps'].append(dict(state=incoming, event=wire_hash(wire)))
        return step(wire, state)

    def dispatch(request):
        trace['dispatches'].append([request.object_id, request.color_id])
        return source(request)

    result = execute(events, observed, dispatch, domain(system.labels))
    trace.update(result)
    if not result['actions'] or result['error'] not in (None, 'invalid_answer'):
        return trace
    # A rejected legacy five-position prediction yields the same blank wire and
    # masked tokens as System.read. Never decode a malformed arbitrary payload.
    last = result['actions'][-1]
    answer_ids = last.get('ids')
    if not answer_payload(answer_ids, len(system.labels)):
        trace['error'] = 'invalid_answer'
        return trace
    wire = system.codec.answers(torch.tensor([answer_ids]))
    trace['answer'] = wire_hash(wire)
    if result['error'] and wire.valid.any():
        return trace
    trace['outputs'] = terminal(system, wire)
    if not result['error'] and any(decode_text(tok, seq) is None for seq in trace['outputs'].values()):
        trace['error'] = 'invalid_text'
    return trace
