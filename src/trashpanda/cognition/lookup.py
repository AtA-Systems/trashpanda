"""Scalar MS5E.1 transport. No interpretation of evidence, keys or answers."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch

from .interfaces import Slots


@dataclass(frozen=True, slots=True)
class Initial:
    pass


@dataclass(frozen=True, slots=True)
class Hit:
    object_id: int
    color_id: int
    room_id: int


@dataclass(frozen=True, slots=True)
class Miss:
    pass


@dataclass(frozen=True, slots=True)
class Finish:
    answer_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Lookup:
    object_id: int
    color_id: int


State = Initial | Hit | Miss
Action = Finish | Lookup


@dataclass(frozen=True, slots=True)
class Domain:
    objects: frozenset[int]
    colors: frozenset[int]
    rooms: frozenset[int]
    concepts: int

    def __post_init__(self):
        if type(self.concepts) is not int or self.concepts < 3:
            raise ValueError('invalid concept count')
        for bank in (self.objects, self.colors, self.rooms):
            if type(bank) is not frozenset or not bank or not all(
                type(i) is int and 2 <= i < self.concepts for i in bank
            ):
                raise ValueError('invalid role inventory')

    def accepts(self, key: Lookup | Hit) -> bool:
        return (type(getattr(key, 'object_id', None)) is int and key.object_id in self.objects
                and type(getattr(key, 'color_id', None)) is int and key.color_id in self.colors)


@dataclass(frozen=True, slots=True)
class MapSource:
    version: str
    records: Mapping[tuple[int, int], int]

    def __post_init__(self):
        if type(self.version) is not str or not self.version.strip() or not isinstance(self.records, Mapping):
            raise ValueError('expected a versioned map')
        records = dict(self.records)
        for key, room in records.items():
            if type(key) is not tuple or len(key) != 2 or not all(
                type(i) is int and i >= 2 for i in (*key, room)
            ):
                raise ValueError('invalid source record')
        object.__setattr__(self, 'records', MappingProxyType(records))

    def __call__(self, request: Lookup) -> Hit | Miss:
        if type(request) is not Lookup or not all(
            type(i) is int and i >= 2 for i in (request.object_id, request.color_id)
        ):
            raise ValueError('invalid lookup')
        key = request.object_id, request.color_id
        room = self.records.get(key)
        return Miss() if room is None else Hit(*key, room)


@dataclass(frozen=True, slots=True)
class Legacy:
    core: Callable[[Slots], torch.Tensor]

    def __call__(self, events: Slots, state: State) -> Finish:
        if type(state) is not Initial:
            raise ValueError('legacy cores are terminal')
        logits = self.core(events)
        if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
                or logits.ndim != 3 or logits.shape[:2] != (1, 5) or logits.size(-1) < 3):
            raise ValueError('expected scalar answer logits')
        if not torch.isfinite(logits).all():
            raise FloatingPointError('nonfinite reader output')
        return Finish(tuple(logits.argmax(dim=-1)[0].tolist()))


def _copy(events: Slots) -> Slots:
    return Slots(events.values.detach().clone(), events.valid.detach().clone())


def _snapshot(events: Slots) -> Slots:
    if type(events) is not Slots or events.values.shape != (1, 32, 256):
        raise ValueError('expected scalar events')
    # Even a completely blank prediction can come from the frozen encoder.
    checked = events.checked(32, 256, required=False)
    records = events.valid.reshape(8, 4)
    if not (records == records[:, :1]).all() or not torch.equal(events.values, checked.values):
        raise ValueError('partial record or nonzero padding')
    return _copy(events)


def _unchanged(events: Slots, original: Slots) -> bool:
    # Numeric equality alone would miss signed-zero changes and dtype swaps.
    return all(isinstance(a, torch.Tensor) and a.layout == torch.strided
               and a.dtype == b.dtype and a.shape == b.shape and a.device == b.device
               and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
               for a, b in ((events.values, original.values), (events.valid, original.valid)))


def answer_payload(ids: tuple[int, ...] | list[int], concepts: int) -> bool:
    """Validate the entire wire payload before interpreting its prefix through END."""
    return (type(ids) in (tuple, list) and len(ids) == 5
            and all(type(i) is int and 0 <= i < concepts for i in ids))


def valid_answer(ids: tuple[int, ...] | list[int], concepts: int) -> bool:
    if not answer_payload(ids, concepts) or 1 not in ids:
        return False
    end = ids.index(1)
    return end > 0 and 0 not in ids[:end]


def execute(events: Slots, step: Callable[[Slots, State], Action],
            source: Callable[[Lookup], Hit | Miss], domain: Domain) -> dict:
    """Charge attempts before invoking either callback. Only a valid Finish succeeds."""
    trace = dict(actions=[], responses=[], core_calls=0, lookups=0, error=None)

    def reject(reason):
        trace['error'] = reason
        return trace

    if type(domain) is not Domain:
        return reject('invalid_domain')
    try:
        original = _snapshot(events)
    except Exception:
        return reject('invalid_events')

    state: State = Initial()
    for turn in range(2):
        wire = _copy(original)
        trace['core_calls'] += 1
        try:
            action = step(wire, state)
        except Exception:
            return reject('core_error')
        if not _unchanged(wire, original):
            return reject('mutated_events')
        if type(action) is Finish:
            ids = getattr(action, 'answer_ids', None)
            if type(ids) is not tuple or len(ids) != 5 or any(type(i) is not int for i in ids):
                return reject('invalid_answer')
            trace['actions'].append({'kind': 'finish', 'ids': list(ids)})
            return trace if valid_answer(ids, domain.concepts) else reject('invalid_answer')
        if type(action) is not Lookup:
            return reject('invalid_action')
        obj, color = getattr(action, 'object_id', None), getattr(action, 'color_id', None)
        if type(obj) is not int or type(color) is not int:
            return reject('invalid_lookup')
        trace['actions'].append({'kind': 'lookup', 'object': obj, 'color': color})
        if not domain.accepts(action):
            return reject('invalid_lookup')
        if turn:
            return reject('repeated_lookup')

        trace['lookups'] += 1
        try:
            state = source(action)
        except Exception:
            return reject('source_error')
        if type(state) is Miss:
            trace['responses'].append({'kind': 'miss'})
        elif (type(state) is Hit and domain.accepts(state)
              and type(getattr(state, 'room_id', None)) is int and state.room_id in domain.rooms):
            trace['responses'].append({'kind': 'hit', 'object': state.object_id,
                                       'color': state.color_id, 'room': state.room_id})
        else:
            return reject('invalid_response')
    raise AssertionError('second turn must terminate')
