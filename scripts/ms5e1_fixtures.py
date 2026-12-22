"""Disposable retired keys and scripted policies for E.1, never production imports."""
from random import Random

from trashpanda.cognition.lookup import Finish, Hit, Initial, Lookup, MapSource
from . import ms5e0b as b
from .ms5c1_plan import pin
from .s18b_data import resolve


def cases():
    """Return an ordered manifest; no fresh key is drawn or held out here."""
    rows = []

    def add(tag, facts, key, local, reply, target, fault=False):
        assert resolve(facts, b.parent.query(key)) == (local,)
        rows.append(dict(tag=tag, facts=facts, key=key, local=local, reply=reply,
                         target=target, fault=fault, call=local == b.MISSING))

    def variants(tag, facts, key, p, index, full):
        a, c = b.ROOMS[(index+1) % 8], b.ROOMS[(index+2) % 8]
        add(tag+'/hit', facts, key, b.MISSING, (*key, a), a)
        if full:
            add(tag+'/changed', facts, key, b.MISSING, (*key, c), c)
            add(tag+'/miss', facts, key, b.MISSING, None, b.MISSING)
            for i, name in enumerate(('wrong_object', 'wrong_color')):
                other = list(key)
                bank = (b.OBJECTS, b.COLORS)[i]
                other[i] = bank[(bank.index(key[i])+1) % 4]
                add(tag+'/'+name, facts, key, b.MISSING, (*other, a), b.MISSING, True)
            if p:
                add(tag+'/excluded', facts, key, b.MISSING, (*key, p), b.CONFLICT)

    rng = Random(19024)
    for i, p in enumerate(b.ROOMS):
        n = b.ROOMS[(i+3) % 8]
        obj, color = i % 4, (i//2) % 4
        x = b.OBJECTS[obj], b.COLORS[color]
        y = x[0], b.COLORS[(color+1) % 4]
        z = b.OBJECTS[(obj+1) % 4], x[1]
        tag = str(i)+'/'
        variants(tag+'bare', (), x, None, i, i == 0)
        if not i:
            for k, alt in enumerate((y, z)):
                variants(tag+'bare'+str(k), (), alt, None, i, False)
        pair = (b.fact(x, p, '+'), b.fact(x, n, '-'))
        for j, facts in enumerate((pair, pair[::-1])):
            prefix = tag+'pair'+str(j)
            add(prefix+'/local', facts, x, p, (*x, n), p)
            if not i:
                add(prefix+'/hidden_change', facts, x, p, None, p)
            variants(prefix+'/absent', facts, (y, z)[j], None, i, False)
        order = rng.sample(range(6), 6)
        for j, (winner, unknown) in enumerate(((x, y), (y, x))):
            facts = [f for k in (x, y) for f in
                     (b.fact(k, p, '+' if k == winner else '-'), b.fact(k, n, '-'))]
            facts.extend((b.fact(z, p, '+'), b.fact(z, p, '-')))
            facts = tuple(facts[pos] for pos in order)
            prefix = tag+'six'+str(j)
            add(prefix+'/local', facts, winner, p, None, p)
            add(prefix+'/conflict', facts, z, b.CONFLICT, (*z, n), b.CONFLICT)
            variants(prefix+'/negative', facts, unknown, p, i, i == 0)
    return rows


def text(row, lang):
    return (b.render(row['facts'], lang) if row['facts'] else None,
            b.parent.questions(row['key'])[lang], lang)


def legacy_indices(rows):
    # Once per distinct nonempty passage/question pair, never select on model output.
    seen = set()
    for i, row in enumerate(rows):
        key = pin((row['facts'], row['key']))
        if row['facts'] and key not in seen:
            seen.add(key)
            yield i


def source(row, labels):
    version = pin((row['reply'], row['fault']))
    if row['fault']:
        hit = Hit(*(labels.index(x) for x in row['reply']))

        def irrelevant(_request):
            return hit
        irrelevant.version = version
        return irrelevant
    mapping = {}
    if row['reply']:
        o, c, room = (labels.index(x) for x in row['reply'])
        mapping[o, c] = room
    return MapSource(version, mapping)


def finish(labels, meaning):
    return Finish((labels.index(meaning), 1, 0, 0, 0))


class Reference:
    """Test double. Receives only predicted events and state, never a fixture or source."""
    def __init__(self, codec, labels):
        self.codec, self.labels = codec, labels

    def __call__(self, wire, state):
        grid = self.codec.unpack_events(wire)[0].tolist()
        *facts, query = [tuple(self.labels[x] for x in event) for event in grid]
        if isinstance(state, Hit):
            facts.append(b.fact((self.labels[state.object_id], self.labels[state.color_id]),
                                self.labels[state.room_id], '+'))
        value, = resolve(facts, query)
        if isinstance(state, Initial) and value == b.MISSING:
            return Lookup(*grid[-1][2:4])
        return finish(self.labels, value)


# Fixed counterexamples evaluated in the same language pipeline, never selected by a live policy.
CHALLENGES = {
    'always_call': '0/pair0/local', 'never_call': '0/bare/hit',
    'mention_only': '0/six0/negative/hit', 'object_only': '0/bare/wrong_color',
    'color_only': '0/bare/wrong_object', 'blind_copy': '0/six0/negative/excluded',
    'wrong_key_right_room': '0/bare/hit', 'wrong_finish': '0/bare/hit', 'blank': '0/bare/hit',
}


class Shortcut(Reference):
    def __init__(self, codec, labels, name):
        super().__init__(codec, labels)
        self.name = name

    def __call__(self, wire, state):
        *facts, q = self.codec.unpack_events(wire)[0].tolist()
        if isinstance(state, Initial):
            if self.name == 'always_call':
                return Lookup(*q[2:4])
            if self.name == 'wrong_key_right_room':
                return Lookup(q[2], self.labels.index(b.COLORS[1]))
            if self.name == 'never_call' or (self.name == 'mention_only' and
                                             any(f[2:4] == q[2:4] for f in facts)):
                return finish(self.labels, b.MISSING)
        else:
            if self.name == 'blank':
                return Finish((0, 0, 0, 0, 0))
            if self.name == 'wrong_finish':
                return finish(self.labels, b.ROOMS[-1])
            if self.name == 'wrong_key_right_room':
                return finish(self.labels, b.ROOMS[1])
            if isinstance(state, Hit) and (self.name == 'blind_copy' or
                    (self.name == 'object_only' and q[2] == state.object_id) or
                    (self.name == 'color_only' and q[3] == state.color_id)):
                return finish(self.labels, self.labels[state.room_id])
        return super().__call__(wire, state)
