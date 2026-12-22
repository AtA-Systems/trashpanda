"""Offline lower bound only. Run python -m scripts.ms5_role_capacity from repo root."""
import json
from itertools import combinations, product

from . import ms5e1_inventory as inv


def historical_groups():
    bank = {frozenset(inv.NAMES[x[0]] for x in (args[0], *args[3:]))
            for _, family, *_, args in inv.data.bank.worlds() if family == 'polarity'}
    bank.update(inv.group(r['facts']) for r in inv.locations(0, 5000))
    bank.update(inv.group(r['facts']) for _, rows in inv.retention() for r in rows)
    return bank


ROOM_SETS = [set(map(frozenset, combinations(rooms, 2)))
             for rooms in combinations(inv.data._ROOMS, 4)]
ROOMS = inv.data._ROOMS
CYCLES = [{frozenset((r, ROOMS[(i+step) % len(ROOMS)])) for i, r in enumerate(ROOMS)}
          for step in (1, 3)]


def room_counts(keys):
    # Two local rooms and two distinct non-excluded hit versions. Even cross-pairs
    # must be safe for every key, including either one-field fault for either query.
    blocked = set().union(*(inv.BLOCKED[k] for k in keys))
    safe = [pairs for pairs in ROOM_SETS if pairs.isdisjoint(blocked)]
    return tuple(sum(len(pairs & cycle) for pairs in safe) for cycle in CYCLES)


def rotation(objects, colors, di, dj):
    """All roles are translations of the full grid, hence visit every key equally."""
    for i, j in product(range(4), range(8)):
        def key(a, b):
            return objects[(i+a*di) % 4], colors[(j+b*dj) % 8]

        q, x, y = key(0, 0), key(0, 1), key(1, 0)
        faults = (key(-1, 0), key(0, -1))
        # Switch the sole local support between the two queries, keeping the
        # third (conflicting) item fixed. The absent control omits q entirely.
        yield (q, x), (q, x, y), faults + (key(-1, 1), key(0, 2))
        yield (q, y), (q, y, key(0, 2)), faults + (key(2, 0), key(1, -1))
        yield (q,), (x, y, key(1, 1)), faults


def bound(keys, spent):
    colors = list(dict(inv.data.f.COLORS))
    objects = [o for o, _ in inv.data.f.OBJECTS if all((o, c) in keys for c in colors)]
    if len(objects) < 16 or len(colors) != 8:
        raise ValueError('insufficient complete quartets')
    floors = []
    for start in range(0, 16, 4):
        for di, dj in product((1, -1), (1, 2, 3, 5, 6, 7)):
            rows = list(rotation(objects[start:start+4], colors, di, dj))
            groups = {frozenset(facts) for _, facts, _ in rows}
            if len(groups) != 96 or not groups.isdisjoint(spent):
                continue
            counts = [room_counts(queries + facts + faults) for queries, facts, faults in rows]
            minima = tuple(map(min, zip(*counts)))
            if all(minima):
                floors.append(minima)
                break
        else:
            raise ValueError('no fresh complete rotation')
    return dict(scope='Familiar keys; fresh triple groups only. No split or reservation.',
                complete_objects=len(objects), disjoint_object_quartets=len(floors),
                keys_per_quartet=32, keys_in_every_role=32*len(floors),
                triples_per_quartet=dict(same_object_switch=32, same_color_switch=32, absent=32),
                min_cycle_pair_and_disjoint_changed_hit_pair_per_triple=min(a for a, _ in floors),
                min_step3_pair_and_disjoint_changed_hit_pair_per_triple=min(b for _, b in floors))


def capacity():
    return bound(inv.ALL - set(inv.e.KEYS) - set(inv.b.KEYS), historical_groups())


if __name__ == '__main__':
    path = inv.ROOT/'ms5e1-roles.json'
    path.write_text(json.dumps(capacity(), indent=2, sort_keys=True) + '\n')
