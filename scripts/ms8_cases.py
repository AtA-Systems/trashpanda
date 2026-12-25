"""Draft paired maintenance issues. Only files, one issue and public are prompt data.

Ask for both complete modules in at most 1024 tokens total, preserving names
and signatures. Module order is dependency first. Only run generated programs
through ms8_wasi.grade, never in the host interpreter.
"""

from dataclasses import dataclass
from textwrap import indent


@dataclass
class Case:
    key: str
    plain: str
    negative: str
    files: dict[str, str]
    public: str
    hidden: str
    solution: dict[str, str]


def package(files: dict[str, str]) -> str:
    """Build guest source. Register both names before loading their bodies."""
    return f"""import sys
from types import ModuleType

_sources = {files!r}
for _name in _sources:
    sys.modules[_name] = ModuleType(_name)
for _name, _source in _sources.items():
    exec(_source, vars(sys.modules[_name]))

def candidate():
    pass
"""


def checks(case: Case, hidden: bool) -> str:
    body = case.public.rstrip("\n") + "\n"
    if hidden:
        body += case.hidden
    return "def check(candidate):\n" + indent(body, "    ")


def _case(key, requirement, details, files, public, hidden, solution):
    # Change only the lead obligation. The detailed contract, including all
    # exceptions and boundaries, is shared byte-for-byte across each pair.
    negative = {
        "parcel-units": "Do not leave receipt rows without gram support or break legacy kilogram calls",
        "seat-batch": "Do not change the seating list while any part of the batch remains unchecked",
        "locale-cache": "Never let two labels share a cache entry unless neither locale nor code differs",
        "draft-history": "No saved snapshot may be left unprotected against later edits",
        "config-errors": "Do not treat a malformed setting as if it were not present",
        "queue-ack": "Never remove queued work whose delivery did not succeed",
        "page-cursor": "Do not page events with a cursor that omits either timestamp or id",
        "alias-routing": "Do not group deliveries while any alias hop remains unresolved",
        "rate-window": "No client may be left without its own independent rolling quota",
        "line-stream": "Never discard an unfinished record just because a chunk has ended",
        "patch-delete": "Do not treat an explicitly null field as if it should no longer exist",
        "retry-budget": "Do not give any job a retry that is not charged to the shared batch budget",
    }[key]
    return Case(
        key,
        f"You must {requirement}. {details}",
        f"{negative}. {details}",
        files,
        public,
        hidden,
        solution,
    )


def cases() -> list[Case]:
    return [
        _case(
            "parcel-units",
            "migrate receipt rows to grams while keeping legacy kilogram calls working",
            "fee takes exactly one of kg (positional or keyword) and grams (keyword only). "
            "Raise TypeError for both or neither. For nonnegative integer weights charge "
            "3 per started kilogram, zero for zero. Each row is a dict with grams or kg; "
            "apply the same rules per row before summing.",
            {
                "freight": """def fee(kg=None, *, grams=None):
    return 3 * (kg or 0)
""",
                "receipt": """from freight import fee

def total(rows):
    return sum(fee(row.get('kg', 0)) for row in rows)
""",
            },
            """from freight import fee
from receipt import total
assert total([{'grams': 1001}, {'kg': 2}]) == 12
assert fee(grams=1) == 3 and fee(2) == 6
""",
            """assert fee(kg=0) == fee(grams=0) == total([]) == 0
assert total([{'grams': 1}, {'grams': 999}, {'grams': 1000}]) == 9
for row in ({}, {'grams': 0, 'kg': 1}):
    for call in (lambda: fee(**row), lambda: total([row])):
        try:
            call()
        except TypeError:
            continue
        assert False
""",
            {
                "freight": """def fee(kg=None, *, grams=None):
    if (kg is None) == (grams is None):
        raise TypeError('provide one weight')
    return 3 * (kg if grams is None else (grams + 999) // 1000)
""",
                "receipt": """from freight import fee

def total(rows):
    return sum(fee(**row) for row in rows)
""",
            },
        ),
        _case(
            "seat-batch",
            "validate the entire reservation batch before changing the seating list",
            "seat accepts only built-in integers from 1 through capacity, otherwise "
            "raise ValueError. reserve appends requested seats in order in place; "
            "duplicates within the iterable or with existing seats also raise ValueError.",
            {
                "seats": """def seat(value, capacity):
    if value > capacity:
        raise ValueError(value)
    return value
""",
                "booking": """from seats import seat

def reserve(taken, requests, capacity):
    for value in requests:
        taken.append(seat(value, capacity))
""",
            },
            """from booking import reserve
from seats import seat
taken = [2]
try:
    reserve(taken, [1, 6], 5)
except ValueError:
    assert taken == [2]
else:
    assert False
reserve(taken, [5, 1], 5)
assert taken == [2, 5, 1]
""",
            """for bad in (0, -1, True, 1.0, '1', 6):
    try:
        seat(bad, 5)
    except ValueError:
        continue
    assert False
assert seat(1, 1) == 1
for batch in ([4, 4], [3, 2], [3, False]):
    try:
        reserve(taken, iter(batch), 5)
    except ValueError:
        assert taken == [2, 5, 1]
    else:
        assert False
reserve(taken, iter([4, 3]), 5)
assert taken == [2, 5, 1, 4, 3]
""",
            {
                "seats": """def seat(value, capacity):
    if type(value) is not int or not 1 <= value <= capacity:
        raise ValueError(value)
    return value
""",
                "booking": """from seats import seat

def reserve(taken, requests, capacity):
    seen = set(taken)
    pending = []
    for value in requests:
        number = seat(value, capacity)
        if number in seen:
            raise ValueError(number)
        seen.add(number)
        pending.append(number)
    taken.extend(pending)
""",
            },
        ),
        _case(
            "locale-cache",
            "isolate cached labels by both locale and code",
            "read calls load(locale, code) once per pair, caching even falsy results "
            "but propagating exceptions without caching them. refresh clears only the "
            "requested locale in the same caller-owned dict. Use tuple keys.",
            {
                "labels": """def read(cache, locale, code, load):
    if not cache.get(code):
        cache[code] = load(locale, code)
    return cache[code]
""",
                "catalog": """from labels import read

def refresh(cache, locale):
    cache.clear()
""",
            },
            """from labels import read
from catalog import refresh
cache = {}
assert read(cache, 'fr', 'a', lambda *_: 'oui') == 'oui'
assert read(cache, 'en', 'a', lambda *_: 'yes') == 'yes'
refresh(cache, 'fr')
assert cache == {('en', 'a'): 'yes'}
""",
            """def broken(*args):
    raise LookupError(args)
for code, value in enumerate((None, '', False)):
    try:
        read(cache, 'fr', code, broken)
    except LookupError:
        assert ('fr', code) not in cache
    else:
        assert False
    assert read(cache, 'fr', code, lambda *_: value) is value
    assert read(cache, 'fr', code, broken) is value
assert read(cache, 'fi', 'x', lambda *args: args) == ('fi', 'x')
refresh(cache, 'fr')
refresh(cache, 'fr')
assert set(cache) == {('en', 'a'), ('fi', 'x')}
""",
            {
                "labels": """def read(cache, locale, code, load):
    key = (locale, code)
    if key not in cache:
        cache[key] = load(locale, code)
    return cache[key]
""",
                "catalog": """def refresh(cache, locale):
    for key in list(cache):
        if key[0] == locale:
            del cache[key]
""",
            },
        ),
        _case(
            "draft-history",
            "isolate document snapshots from later edits",
            "A document is a dict of lists of strings. snapshot copies it. save appends "
            "a snapshot to history only when different from the latest entry. restore "
            "returns an independent copy of the latest entry without consuming it, "
            "or None for empty history.",
            {
                "drafts": """def snapshot(doc):
    return doc.copy()
""",
                "history": """from drafts import snapshot

def save(history, doc):
    history.append(snapshot(doc))

def restore(history):
    return history.pop() if history else None
""",
            },
            """from drafts import snapshot
from history import save, restore
log = []
doc = {'tags': ['one']}
save(log, doc)
doc['tags'].append('two')
assert restore(log) == {'tags': ['one']}
assert len(log) == 1
""",
            """copy = snapshot(doc)
copy['tags'].clear()
assert doc['tags'] == ['one', 'two']
save(log, doc)
save(log, snapshot(doc))
restore(log)['tags'].clear()
assert len(log) == 2 and restore(log) == doc
save(log, log[0])
assert len(log) == 3 and restore(log) == log[0]
assert restore([]) is None
save(log, {})
assert restore(log) == {}
""",
            {
                "drafts": """def snapshot(doc):
    return {key: values.copy() for key, values in doc.items()}
""",
                "history": """from drafts import snapshot

def save(history, doc):
    if not history or history[-1] != doc:
        history.append(snapshot(doc))

def restore(history):
    return snapshot(history[-1]) if history else None
""",
            },
        ),
        _case(
            "config-errors",
            "distinguish missing settings from malformed settings",
            "number returns int(data[key]); preserve missing KeyError and chain conversion "
            "TypeError or ValueError into ValueError(key). setting returns its default "
            "only for missing keys. Propagate unrelated errors unchanged.",
            {
                "settings": """def number(data, key):
    return int(data.get(key, 0))
""",
                "profile": """from settings import number

def setting(data, key, default):
    try:
        return number(data, key) or default
    except Exception:
        return default
""",
            },
            """from settings import number
from profile import setting
assert setting({'size': '0'}, 'size', 8) == 0
assert setting({}, 'size', 8) == 8
try:
    setting({'size': '?'}, 'size', 8)
except ValueError as error:
    assert error.args == ('size',)
else:
    assert False
""",
            """assert number({'x': ' -2 '}, 'x') == -2
try:
    number({}, 'x')
except KeyError as exc:
    assert exc.args == ('x',)
else:
    assert False
for value, kind in ((None, TypeError), ('bad', ValueError)):
    try:
        number({'x': value}, 'x')
    except ValueError as exc:
        assert exc.args == ('x',) and isinstance(exc.__cause__, kind)
    else:
        assert False
fault = RuntimeError()
class Broken:
    def __int__(self):
        raise fault
try:
    setting({'x': Broken()}, 'x', 9)
except RuntimeError as exc:
    assert exc is fault
else:
    assert False
""",
            {
                "settings": """def number(data, key):
    value = data[key]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(key) from exc
""",
                "profile": """from settings import number

def setting(data, key, default):
    if key not in data:
        return default
    return number(data, key)
""",
            },
        ),
        _case(
            "queue-ack",
            "remove queued work only after successful delivery",
            "peek returns the first list item without mutation or raises IndexError "
            "when empty. drain calls send in FIFO order, removing each item on normal "
            "return regardless of result. Stop after limit items (None means all), "
            "return the count and propagate send errors with unsent work intact.",
            {
                "outbox": """def peek(queue):
    return queue.pop(0)
""",
                "dispatch": """from outbox import peek

def drain(queue, send, limit=None):
    count = 0
    while queue and count < (limit or len(queue)):
        send(peek(queue))
        count += 1
    return count
""",
            },
            """from outbox import peek
from dispatch import drain
q = ['a', 'b', 'c']
seen = []
assert drain(q, seen.append) == 3
assert seen == ['a', 'b', 'c'] and q == []
q.append(0)
assert peek(q) == 0 and q == [0]
""",
            """q.extend([None, 2, 3])
assert drain(q, seen.append, 0) == 0 and len(q) == 4
assert drain(q, seen.append, 1) == 1 and seen[-1] == 0
fault = IndexError('send')
def send(item):
    assert q[0] == item
    if item == 2:
        raise fault
    return False
try:
    drain(q, send)
except IndexError as exc:
    assert exc is fault and q == [2, 3]
else:
    assert False
assert drain(q, seen.append, 9) == 2 and seen[-2:] == [2, 3]
try:
    peek([])
except IndexError:
    pass
else:
    assert False
""",
            {
                "outbox": """def peek(queue):
    return queue[0]
""",
                "dispatch": """from outbox import peek

def drain(queue, send, limit=None):
    count = 0
    while queue and (limit is None or count < limit):
        send(peek(queue))
        del queue[0]
        count += 1
    return count
""",
            },
        ),
        _case(
            "page-cursor",
            "page events using the full (timestamp, id) cursor",
            "Events are unique integer pairs. after returns a new sorted list strictly "
            "past the cursor, or all for None. page returns (list, next_cursor) for a "
            "positive size; use the last returned pair only if more remain, else None. "
            "Leave inputs untouched and support one-shot iterables.",
            {
                "events": """def after(rows, cursor):
    return [row for row in rows if cursor is None or row[0] > cursor[0]]
""",
                "pages": """from events import after

def page(rows, cursor, size):
    batch = after(rows, cursor)[:size]
    return batch, batch[-1] if batch else None
""",
            },
            """from events import after
from pages import page
rows = [(2, 1), (1, 2), (1, 1)]
assert page(rows, None, 1) == ([(1, 1)], (1, 1))
assert page(rows, (1, 1), 2) == ([(1, 2), (2, 1)], None)
""",
            """assert rows == [(2, 1), (1, 2), (1, 1)]
assert after(iter(rows), (1, 0)) == sorted(rows)
assert page(iter(rows), (1, 1), 1) == ([(1, 2)], (1, 2))
assert page(rows, (2, 1), 5) == ([], None)
assert page([], None, 1) == ([], None)
assert after(rows, (1, 2)) == [(2, 1)]
""",
            {
                "events": """def after(rows, cursor):
    return sorted(row for row in rows if cursor is None or row > cursor)
""",
                "pages": """from events import after

def page(rows, cursor, size):
    remaining = after(rows, cursor)
    batch = remaining[:size]
    return batch, batch[-1] if len(remaining) > size else None
""",
            },
        ),
        _case(
            "alias-routing",
            "resolve multi-hop aliases before grouping deliveries",
            "resolve follows exact string keys to a terminal name, raising "
            "ValueError(start) on a reachable cycle. group takes (name, payload) "
            "pairs and returns a dict of terminal names to payload lists in input "
            "order, retaining duplicates. Leave the alias map unchanged.",
            {
                "aliases": """def resolve(aliases, start):
    return aliases.get(start, start)
""",
                "routes": """from aliases import resolve

def group(aliases, pairs):
    return {resolve(aliases, name): [value] for name, value in pairs}
""",
            },
            """from aliases import resolve
from routes import group
links = {'a': 'b', 'b': 'c'}
assert group(links, [('a', 1), ('c', 2)]) == {'c': [1, 2]}
assert resolve(links, 'a') == 'c'
""",
            """assert links == {'a': 'b', 'b': 'c'}
links.update(x='y', y='x', z='x', w='w')
assert group(links, iter([('b', 0), ('d', None), ('a', 0)])) == {'c': [0, 0], 'd': [None]}
for start in ('w', 'z'):
    try:
        group(links, [(start, 1)])
    except ValueError as exc:
        assert exc.args == (start,)
    else:
        assert False
assert resolve({'': 'end'}, '') == 'end'
""",
            {
                "aliases": """def resolve(aliases, start):
    seen = set()
    name = start
    while name in aliases:
        if name in seen:
            raise ValueError(start)
        seen.add(name)
        name = aliases[name]
    return name
""",
                "routes": """from aliases import resolve

def group(aliases, pairs):
    result = {}
    for name, value in pairs:
        result.setdefault(resolve(aliases, name), []).append(value)
    return result
""",
            },
        ),
        _case(
            "rate-window",
            "enforce independent rolling quotas for each client",
            "recent returns a new list keeping timestamps strictly greater than now - span. "
            "allow updates only that client’s list in state, pruning on every call and "
            "appending now only if below limit. Return a bool. Times are nondecreasing, "
            "span positive, limit nonnegative; equal timestamps count separately.",
            {
                "windows": """def recent(times, now, span):
    return [t for t in times if t >= now - span]
""",
                "quota": """from windows import recent

def allow(state, client, now, span, limit):
    times = recent(state.get(client, []), now, span)
    times.append(now)
    state[client] = times
    return len(times) <= limit
""",
            },
            """from windows import recent
from quota import allow
state = {}
assert allow(state, 'a', 0, 5, 1) is True
assert allow(state, 'a', 4, 5, 1) is False
assert allow(state, 'a', 5, 5, 1) is True
assert state == {'a': [5]}
""",
            """times = [1, 2, 2]
assert recent(times, 6, 5) == [2, 2] and times == [1, 2, 2]
assert recent(times, 2, 5) is not times
assert allow(state, 'b', 5, 5, 2) is True
assert allow(state, 'b', 5, 5, 2) is True
assert allow(state, 'b', 5, 5, 2) is False
assert allow(state, 'a', 10, 5, 0) is False
assert state == {'a': [], 'b': [5, 5]}
""",
            {
                "windows": """def recent(times, now, span):
    return [t for t in times if t > now - span]
""",
                "quota": """from windows import recent

def allow(state, client, now, span, limit):
    times = recent(state.get(client, []), now, span)
    state[client] = times
    if len(times) >= limit:
        return False
    times.append(now)
    return True
""",
            },
        ),
        _case(
            "line-stream",
            "preserve partial records across text chunks",
            "split returns (complete_lines, remainder) for one string. LF ends a "
            "line; remove exactly one immediately preceding CR. read_lines yields "
            "lines lazily from arbitrary chunks, including empty lines, then a final "
            "nonempty remainder unchanged. Preserve all other whitespace.",
            {
                "records": """def split(text):
    return text.splitlines(), ''
""",
                "streaming": """from records import split

def read_lines(chunks):
    for chunk in chunks:
        lines, rest = split(chunk)
        yield from lines
""",
            },
            r"""from records import split
from streaming import read_lines
assert split('a\nb') == (['a'], 'b')
assert list(read_lines(['a\r', '\nb', 'c'])) == ['a', 'bc']
""",
            r"""assert split('\r\r\n\n \r') == (['\r', ''], ' \r')
assert list(read_lines(['', '\n', ' ', '', '\n'])) == ['', ' ']
assert list(read_lines([])) == []
assert list(read_lines(['x\r', 'y\r'])) == ['x\ry\r']
def chunks():
    yield 'first\nsecond\n'
    assert False
lines = read_lines(chunks())
assert next(lines) == 'first' and next(lines) == 'second'
""",
            {
                "records": r"""def split(text):
    *lines, rest = text.split('\n')
    return [line.removesuffix('\r') for line in lines], rest
""",
                "streaming": """from records import split

def read_lines(chunks):
    rest = ''
    for chunk in chunks:
        lines, rest = split(rest + chunk)
        yield from lines
    if rest:
        yield rest
""",
            },
        ),
        _case(
            "patch-delete",
            "distinguish deleting a field from assigning a null value",
            "apply returns a new shallow dict with changes overlaid, deleting only "
            "values identical to DELETE and ignoring absent deletions. combine returns "
            "one equivalent patch for applying first then second to any base. Preserve "
            "inputs and allow arbitrary values.",
            {
                "fields": """DELETE = object()

def apply(base, changes):
    result = base.copy()
    for key, value in changes.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result
""",
                "patches": """from fields import apply

def combine(first, second):
    return apply(first, second)
""",
            },
            """from fields import DELETE, apply
from patches import combine
base = {'x': 1, 'y': 2}
assert apply(base, {'x': DELETE, 'y': None}) == {'y': None}
patch = combine({'x': 3}, {'x': DELETE})
assert apply(base, patch) == {'y': 2}
""",
            """assert base == {'x': 1, 'y': 2}
class Equal:
    def __eq__(self, other):
        return True
value = Equal()
assert apply({}, {'z': value})['z'] is value
first = {'x': DELETE, 'y': 0}
second = {'x': False, 'z': DELETE}
merged = combine(first, second)
assert merged['z'] is DELETE and merged['x'] is False
for initial in ({}, base, {'z': None}):
    assert apply(initial, merged) == apply(apply(initial, first), second)
assert first == {'x': DELETE, 'y': 0} and second == {'x': False, 'z': DELETE}
assert apply(base, {}) is not base
""",
            {
                "fields": """DELETE = object()

def apply(base, changes):
    result = base.copy()
    for key, value in changes.items():
        if value is DELETE:
            result.pop(key, None)
        else:
            result[key] = value
    return result
""",
                "patches": """def combine(first, second):
    return {**first, **second}
""",
            },
        ),
        _case(
            "retry-budget",
            "share a single retry budget across all jobs in a batch",
            "run calls a zero-argument job and returns its result. Only TimeoutError "
            'may retry; decrement budget["left"] once per retry, propagating the '
            "original error when exhausted. collect takes a nonnegative retry count "
            "and returns results in order, stopping on the first unhandled error.",
            {
                "attempts": """def run(job, budget):
    while True:
        try:
            return job()
        except Exception:
            if not budget['left']:
                raise
            budget['left'] -= 1
""",
                "batch": """from attempts import run

def collect(jobs, retries):
    return [run(job, {'left': retries}) for job in jobs]
""",
            },
            """from attempts import run
from batch import collect
calls = []
def flaky():
    calls.append(1)
    if len(calls) % 2:
        raise TimeoutError()
    return 7
assert collect([flaky], 1) == [7]
try:
    collect([flaky, flaky], 1)
except TimeoutError:
    assert len(calls) == 5
else:
    assert False
""",
            """budget = {'left': 2}
assert run(lambda: None, budget) is None and budget['left'] == 2
fault = ValueError('stop')
def bad():
    raise fault
try:
    run(bad, budget)
except ValueError as exc:
    assert exc is fault and budget['left'] == 2
else:
    assert False
errors = [TimeoutError(i) for i in range(3)]
sequence = iter(errors)
def stalled():
    raise next(sequence)
try:
    run(stalled, budget)
except TimeoutError as exc:
    assert exc is errors[-1] and budget['left'] == 0
else:
    assert False
assert collect(iter([lambda: 0, lambda: 1]), 0) == [0, 1]
""",
            {
                "attempts": """def run(job, budget):
    while True:
        try:
            return job()
        except TimeoutError:
            if not budget['left']:
                raise
            budget['left'] -= 1
""",
                "batch": """from attempts import run

def collect(jobs, retries):
    budget = {'left': retries}
    return [run(job, budget) for job in jobs]
""",
            },
        ),
    ]
