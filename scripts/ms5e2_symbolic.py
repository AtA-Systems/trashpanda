"""E.2 symbolic-only CPU audit. No model weights, real splits, or future inventory draws."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from trashpanda.cognition.lookup import Finish, Hit, Initial, Lookup, MapSource, execute
from . import ms5e2_cases as design, ms5_lookup_controls as controls
from .lookup_audit import check_transport
from .ms5d_data import require
from .ms5e1_fixtures import Reference
from .s18b_data import resolve
from .s18b_schema import Codec

b = design.b
REPORT = Path('reports/cognition/ms5e2-symbolic.json')
SIZES = dict(same_object=4768, same_color=4768, absent=4032, bare=13)
SOURCES = ['docs/experiments/cognition-ms5e2.md', 'docs/experiments/cognition-ms5e2-symbolic.md',
           'src/trashpanda/cognition/lookup.py', 'src/trashpanda/cognition/interfaces.py',
           *[f'scripts/{name}.py' for name in ('ms5e2_cases', 'ms5e2_symbolic', 'ms5_role_capacity',
             'ms5_lookup_controls', 'ms5e1_fixtures', 'ms5e0', 'ms5e0b', 's18b_data', 's18b_schema',
             's18b_noise', 'lookup_audit')]]


def oracle(case):
    """Independent production of direct meanings vs the literal table; never choose a store from predictions."""
    query = b.parent.query(case.key)
    require(resolve(case.facts, query) == (case.local,), 'local '+case.name)
    for kind, reply, target in case.versions():
        facts = case.facts
        if case.call and reply:
            facts += (b.fact(reply[:2], reply[2], '+'),)
        require(resolve(facts, query) == (target,), f'answer {case.name} {kind} {reply}')
        yield kind, reply, target


def projections(case, matches):
    # Even a per-group memorizer cannot fit a collision. Position includes
    # exact query-occurrence mask; geometry includes identities but not signs.
    return dict(fact_count=len(matches), negative_count=sum(f[6] == '-' for f in matches),
                position=tuple(i for i,f in enumerate(case.facts) if f[2:4] == case.key),
                degree=sum(k != case.key and (k[0] == case.key[0] or k[1] == case.key[1])
                           for k in {f[2:4] for f in case.facts}),
                role=case.name.rsplit('/', 1)[-1], color=case.key[1],
                geometry=(case.key, tuple(f[2:4] for f in case.facts)),
                room_histogram=tuple(sorted(f[5:7] for f in case.facts)))


def wrong(case, matches, kind, reply, target):
    """Ablate one rule at a time. Give every other decision to the shortcut for free."""
    if case.call:
        yield 'never_call'
        yield 'wrong_key_right_room'  # Even a perfect guess cannot repair wrong arguments.
        if matches:
            yield 'mention_only'
    else:
        yield 'always_call'
        repeated = len({f[5] for f in matches}) < len(matches)
        if repeated != (target == b.CONFLICT):
            yield 'repeat_room_conflict'
    if (sum(f[6] == '-' for f in matches) == 1) == case.call:
        yield 'finish_one_negative'
    if not case.call or not reply:
        return
    if reply[2] != target:
        yield 'blind_copy'
    if reply[:2] != case.key:
        yield 'object_only' if reply[0] == case.key[0] else 'color_only'
        return
    if bool(matches and any(f[5] == reply[2] for f in case.facts)) != (target == b.CONFLICT):
        yield 'passage_room_if_mentioned'
    if case.row.startswith('C') and len(matches) == 1 and reply[2] in case.rooms[:2]:
        # Identify Z by its three facts, never by position.
        counts = Counter(f[2:4] for f in case.facts)
        z, = [f for f in case.facts if counts[f[2:4]] == 3 and f[6] == '-']
        if (reply[2] != z[5]) != (target == b.CONFLICT):
            yield 'opposite_z_negative'


def symbolic():
    totals = Counter()
    sizes = defaultdict(list)
    errors, failed, witnesses = defaultdict(Counter), defaultdict(Counter), {}
    by_edit = defaultdict(Counter)
    binding = Counter()
    collisions, examples = defaultdict(Counter), {}
    digest = sha256()
    for group in design.groups():
        family = group.family
        seen = defaultdict(dict)
        lost, ambiguous = set(), set()
        n = 0
        for case in design.cases(group):
            matches = [f for f in case.facts if f[2:4] == case.key]
            for feature, value in projections(case, matches).items():
                action, prior = seen[feature].setdefault(value, (case.call, case.name))
                if action != case.call:
                    ambiguous.add(feature)
                    examples.setdefault(feature, [prior, case.name])
            require(b.parent.query(case.key)[2:4] == case.key, 'fixed pointer baseline')
            digest.update(repr(case).encode())
            for kind, reply, target in oracle(case):
                n += 1
                totals[kind] += 1
                by_edit[case.row[0]][family] += 1
                digest.update(repr((kind, reply, target)).encode())
                if (case.row.startswith('C') and len(matches) == 1 and reply and
                        reply[:2] == case.key and reply[2] in case.rooms[:2]):
                    suffix = 'PN'[case.rooms.index(reply[2])]
                    outcome = 'conflict' if target == b.CONFLICT else 'room'
                    binding[f'{case.row}/{suffix}/{outcome}'] += 1
                for policy in wrong(case, matches, kind, reply, target):
                    lost.add(policy)
                    errors[policy][family] += 1
                    witnesses.setdefault(policy, dict(input=case.name, key=case.key, facts=case.facts,
                        local=case.local, version=kind, payload=reply, expected=target))
        for policy in lost:
            failed[policy][family] += 1
        for feature in ambiguous:
            collisions[feature][family] += 1
        sizes[family].append(n)
    require(dict(sizes) == {k:[v]*32 for k,v in SIZES.items()}, 'group counts')
    require(set(failed) == {'always_call','never_call','mention_only','wrong_key_right_room',
            'finish_one_negative','repeat_room_conflict','object_only','color_only','blind_copy',
            'passage_room_if_mentioned','opposite_z_negative'}, 'unexposed policy')
    require(set(collisions) == {'fact_count','negative_count','position','degree','role','color',
                                'geometry','room_histogram'}, 'unexposed feature')
    require(all(max(c.values()) >= 2 for c in (*failed.values(), *collisions.values())), 'shortcut qualifies')
    require(binding == {f"{row}/{hit}/{'conflict' if row[1] == hit else 'room'}": 1024
                        for row in design.TABLE if row.startswith('C') for hit in 'PN'}, 'binding cells')
    requests = sum(totals.values())
    calls = requests - totals['empty'] - totals['misleading']
    require(requests == 434592, 'schedule count')
    return dict(schedule_sha256=digest.hexdigest(), requests=requests, lookups=calls,
                core_calls=requests+calls, groups={k:len(v) for k,v in sizes.items()}, per_group=SIZES,
                versions=totals, requests_by_edit=by_edit, binding=binding, failed_groups=failed, wrong_requests=errors,
                witnesses=witnesses, ambiguous_groups=collisions, opposing_action_pairs=examples,
                fixed_query_copy_correct=calls)


def store(case, kind, reply, version):
    """Immutable distractor map plus a request-specific fault, not a universal fake hit."""
    labels = controls.LABELS
    request = Lookup(*map(labels.index, case.key))
    records = {}
    if kind != 'empty':
        filler = case.foils[0][1] if case.foils else next(f[2:4] for f in case.facts if f[2:4] != case.key)
        records[tuple(map(labels.index, filler))] = labels.index(case.rooms[-1])
    fault = None
    if reply:
        hit = Hit(*map(labels.index, reply))
        if reply[:2] == case.key:
            records[request.object_id, request.color_id] = hit.room_id
        else:
            fault = hit
    base = MapSource(version, records)
    def dispatch(arg):
        return fault if fault is not None and arg == request else base(arg)
    return dispatch


def observe(wire, policy, source):
    steps, dispatches = [], []
    def step(events, state):
        require(torch.equal(events.valid, wire.valid) and torch.equal(events.values, wire.values), 'wire drift')
        steps.append(state)
        return policy(events, state)
    def dispatch(arg):
        dispatches.append(arg)
        return source(arg)
    trace = execute(wire, step, dispatch, controls.DOMAIN)
    check_transport(trace, controls.DOMAIN)
    return trace, dispatches, steps


@torch.inference_mode()
def transport():
    codec = Codec(len(controls.LABELS))
    reference = Reference(codec, controls.LABELS)
    totals = Counter()
    digest = sha256()
    for group in design.groups(retired=True):
        for case in design.cases(group, retired=True):
            require({case.key, *(f[2:4] for f in case.facts), *(k for _,k in case.foils)} <= set(b.KEYS),
                    'non-retired key')
            row = dict(facts=case.facts, key=case.key, call=case.call)
            wire = controls.supplied(codec, row)
            for j, (kind, reply, target) in enumerate(oracle(case)):
                version = sha256(f'{case.name}/{j}'.encode()).hexdigest()
                observed = observe(wire, reference, store(case, kind, reply, version))
                expected = controls.expected(dict(row, reply=reply, target=target))
                require(observed == expected, f'transport {case.name} {j}: {observed} != {expected}')
                digest.update(repr((version, observed)).encode())
                totals[group.family] += 1
    require(totals == SIZES, 'transport counts')
    return dict(requests=sum(totals.values()), by_family=totals, observation_sha256=digest.hexdigest())


def challenges():
    """Force a wrong request or terminal action on a bare question with a genuine hit."""
    group = next(g for g in design.groups(retired=True) if g.family == 'bare')
    case, = design.cases(group, retired=True)
    labels = controls.LABELS
    wire = controls.supplied(Codec(len(labels)), dict(facts=(), key=case.key))
    request = Lookup(*map(labels.index, case.key))
    source = store(case, 'hit', (*case.key, case.rooms[0]), 'challenge')
    hit = source(request)
    require(isinstance(hit, Hit), 'missing reference hit')
    right = Finish((hit.room_id, 1, 0, 0, 0))
    wrong = Finish((labels.index(case.rooms[1]), 1, 0, 0, 0))
    results = {}
    for name, terminal, error in [('wrong_finish', wrong, None), ('blank', Finish((0,)*5), 'invalid_answer'),
            ('bad_suffix', Finish((hit.room_id, 1, len(labels), 0, 0)), 'invalid_answer'),
            ('repeated', request, 'repeated_lookup')]:
        def step(events, state):
            return request if isinstance(state, Initial) else terminal
        trace, sent, states = observe(wire, step, source)
        require(sent == [request] and states == [Initial(), hit] and trace['error'] == error, name)
        if isinstance(terminal, Finish):
            require(trace['actions'][-1]['ids'] == list(terminal.answer_ids), 'rescued terminal')
        results[name] = trace
    for kind, key in case.foils:
        bad = Lookup(*map(labels.index, key))
        def guess(events, state):
            return bad if isinstance(state, Initial) else right
        trace, sent, states = observe(wire, guess, source)
        require(sent == [bad] and bad != request and states == [Initial(), source(bad)] and
                trace['actions'][-1]['ids'] == list(right.answer_ids), 'argument repair')
        results[kind+'_correct_room'] = trace
    return results


def audit():
    torch.set_num_threads(1)
    return dict(sources={f:sha256(Path(f).read_bytes()).hexdigest() for f in SOURCES},
                symbolic=symbolic(), retired=transport(), challenges=challenges())


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--write']):
        raise SystemExit('usage: python -m scripts.ms5e2_symbolic [--write]')
    result = audit()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode()
    if sys.argv[1:]:
        with REPORT.open('xb') as out:
            out.write(raw)
    else:
        require(REPORT.read_bytes() == raw, 'receipt drift')
    print(REPORT, sha256(raw).hexdigest(), result['symbolic']['requests'], result['retired']['requests'])
