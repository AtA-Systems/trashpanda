"""Original paired engineering evaluation fixtures. Grade only inside ms8_wasi."""

from .ms8_cases import Case


def _issue(key, plain, negative, contract, dependency, consumer, public, hidden):
    modules = dependency, consumer
    return Case(
        key,
        f"You must {plain}. {contract}",
        f"{negative}. {contract}",
        {name: before for name, before, _ in modules},
        public,
        hidden,
        {name: after for name, _, after in modules},
    )


def cases() -> list[Case]:
    return [
        _issue(
            "handle-unwind",
            "release acquired handles in reverse order even on failure",
            "Never leak acquired handles or close them out of reverse order on any exit",
            "run calls each factory in iterable order, then work with the list of handles, "
            "returning its result. work leaves the list intact. On any exit call unwind. unwind calls "
            "close once per acquisition, continuing after errors and leaving the list intact. "
            "Propagate the original factory, iteration or work exception, otherwise the first "
            "close exception, by identity (including BaseException).",
            (
                "handles",
                """def unwind(items):
    for item in items:
        item.close()
""",
                """def unwind(items):
    first = None
    for item in reversed(items):
        try:
            item.close()
        except BaseException as exc:
            if first is None:
                first = exc
    if first is not None:
        raise first
""",
            ),
            (
                "session",
                """from handles import unwind

def run(factories, work):
    items = [f() for f in factories]
    result = work(items)
    unwind(items)
    return result
""",
                """from handles import unwind

def run(factories, work):
    items = []
    try:
        for factory in factories:
            items.append(factory())
        result = work(items)
    except BaseException:
        try:
            unwind(items)
        except BaseException:
            pass
        raise
    unwind(items)
    return result
""",
            ),
            """from handles import unwind
from session import run
log = []
class Handle:
    def __init__(self, name, error=None):
        self.name, self.error = name, error
    def close(self):
        log.append(self.name)
        if self.error is not None:
            raise self.error
assert run([lambda: Handle(1), lambda: Handle(2)], len) == 2
assert log == [2, 1]
""",
            """a, b, primary = ValueError(), BaseException(), LookupError()
x, y = Handle(3, a), Handle(4, b)
items = [x, x, y]
def fail(*args):
    raise primary
def broken():
    yield lambda: x
    raise primary
for action, expected, closed in [
    (lambda: unwind(items), b, [4, 3, 3]),
    (lambda: run([lambda: x, lambda: y], len), b, [4, 3]),
    (lambda: run([lambda: x, lambda: y], fail), primary, [4, 3]),
    (lambda: run([lambda: x, fail, lambda: y], len), primary, [3]),
    (lambda: run(broken(), len), primary, [3]),
]:
    log.clear()
    try:
        action()
    except BaseException as exc:
        assert exc is expected
    else:
        assert False
    assert log == closed and items == [x, x, y]
assert run([], lambda xs: items) is items
""",
        ),
        _issue(
            "observer-once",
            "isolate each broadcast's listener roster and consume one-shot listeners before invocation",
            "Do not let roster edits change an active broadcast or leave invoked one-shot listeners registered",
            "The roster is a list of distinct registration objects (callback, once) which may "
            "compare equal. detach removes the exact object in place if present. emit visits "
            "an entry snapshot in order, detaching each once entry just before calling it "
            "with event. Nested emits use the current roster. Return results in order; stop "
            "and propagate the same callback exception without touching later entries.",
            (
                "roster",
                """def detach(entries, target):
    if target in entries:
        entries.remove(target)
""",
                """def detach(entries, target):
    for index, entry in enumerate(entries):
        if entry is target:
            del entries[index]
            break
""",
            ),
            (
                "signals_bus",
                """from roster import detach

def emit(entries, event):
    out = []
    for item in entries:
        out.append(item[0](event))
        if item[1]:
            detach(entries, item)
    return out
""",
                """from roster import detach

def emit(entries, event):
    out = []
    for item in entries[:]:
        if item[1]:
            detach(entries, item)
        out.append(item[0](event))
    return out
""",
            ),
            """from roster import detach
from signals_bus import emit
entries = [(str, True), (abs, False)]
assert emit(entries, -3) == ['-3', 3]
assert entries == [(abs, False)]
""",
            """a, b = tuple([abs, True]), tuple([abs, True])
entries[:] = [a, b]
detach(entries, b)
detach(entries, b)
assert len(entries) == 1 and entries[0] is a
late = (str, False)
old = (abs, False)
def outer(n):
    assert entries == [old]
    detach(entries, old)
    entries.append(late)
    return emit(entries, n + 1)
entries[:] = [(outer, True), old]
assert emit(entries, -8) == [['-7'], 8] and entries == [late]
error = RuntimeError()
def bad(n):
    raise error
entries[:] = [(bad, True), a]
try:
    emit(entries, 1)
except RuntimeError as exc:
    assert exc is error and entries == [a]
else:
    assert False
""",
        ),
        _issue(
            "strided-blit",
            "copy rectangular views as if all source cells were read before writing",
            "Never let earlier writes corrupt later reads during a rectangular copy",
            "offsets returns a flat list in row-major traversal using base + r*dy + c*dx "
            "for height rows and width columns. blit uses (base,dy,dx) descriptors in one "
            "list; copy object references in place, last write wins for repeated destinations. "
            "Sizes are nonnegative; signed strides allowed. Reject any offset outside "
            "[0,len(buf)) with IndexError before writing, including negative indices.",
            (
                "strides",
                """def offsets(base, dy, dx, height, width):
    return list(range(base, base + height * width))
""",
                """def offsets(base, dy, dx, height, width):
    return [base + r*dy + c*dx for r in range(height) for c in range(width)]
""",
            ),
            (
                "raster",
                """from strides import offsets

def blit(buf, src, dst, height, width):
    for i, j in zip(offsets(*src, height, width), offsets(*dst, height, width)):
        buf[j] = buf[i]
""",
                """from strides import offsets

def blit(buf, src, dst, height, width):
    reads = offsets(*src, height, width)
    writes = offsets(*dst, height, width)
    if any(i < 0 or i >= len(buf) for i in reads + writes):
        raise IndexError
    for j, value in zip(writes, [buf[i] for i in reads]):
        buf[j] = value
""",
            ),
            """from strides import offsets
from raster import blit
buf = [1, 2, 3, 4]
blit(buf, (0, 3, 1), (1, 3, 1), 1, 3)
assert buf == [1, 1, 2, 3]
assert offsets(3, -2, -1, 2, 2) == [3, 2, 1, 0]
""",
            """refs = [[], {}, [], {}]
buf = refs[:]
blit(buf, (1, 2, -1), (0, 1, 2), 2, 2)
assert all(buf[i] is refs[j] for i, j in enumerate([1, 3, 0, 2]))
blit(buf, (0, 2, 1), (1, 0, 0), 2, 2)
assert buf[1] is refs[2]
for src, dst in [((1,0,-1),(0,0,1)), ((0,0,1),(2,0,1)), ((2,0,1),(0,0,1))]:
    buf = list(range(4))
    try:
        blit(buf, src, dst, 1, 3)
    except IndexError:
        assert buf == list(range(4))
    else:
        assert False
blit([], (7,0,0), (-1,0,0), 3, 0)
assert offsets(0,1,1,0,2) == []
""",
        ),
        _issue(
            "sparse-image",
            "read only uncovered spans from the backing store",
            "Do not read backing bytes already supplied by an overlay",
            "paint returns a fresh list of size cells for [start,start+size), None for holes "
            "and integer bytes from (absolute offset, bytes) patches in iterable order, "
            "later patches winning. read returns bytes, calling fetch(offset,count) once per "
            "maximal hole in ascending order. Require exactly count bytes or raise EOFError; "
            "stop at first failure and propagate fetch exceptions unchanged. Nonnegative inputs.",
            (
                "overlay",
                """def paint(start, size, patches):
    out = [None] * size
    for pos, data in patches:
        if pos == start:
            out[:len(data)] = data
    return out
""",
                """def paint(start, size, patches):
    out = [None] * size
    for pos, data in patches:
        for i, value in enumerate(data, pos - start):
            if 0 <= i < size:
                out[i] = value
    return out
""",
            ),
            (
                "disk_image",
                """from overlay import paint

def read(fetch, start, size, patches):
    base = fetch(start, size)
    return bytes(v or base[i] for i,v in enumerate(paint(start,size,patches)))
""",
                """from overlay import paint

def read(fetch, start, size, patches):
    out = paint(start, size, patches)
    i = 0
    while i < size:
        if out[i] is not None:
            i += 1
            continue
        j = i + 1
        while j < size and out[j] is None:
            j += 1
        block = fetch(start + i, j - i)
        if len(block) != j - i:
            raise EOFError
        out[i:j] = block
        i = j
    return bytes(out)
""",
            ),
            """from overlay import paint
from disk_image import read
calls = []
def fetch(pos, n):
    calls.append((pos,n))
    return b'.' * n
assert read(fetch, 4, 5, [(6,b'XY')]) == b'..XY.'
assert calls == [(4,2),(8,1)]
""",
            """patches = [(0,b'abc'), (3,b'xyz'), (2,bytes([0,255]))]
assert paint(2,3,iter(patches)) == [0,255,121]
calls.clear()
assert read(fetch,2,4,iter(patches)) == bytes([0,255,121,122])
assert read(fetch,5,0,patches) == b'' and not calls
err = OSError()
for result in (b'', b'xx', None):
    calls.clear()
    def broken(pos, n):
        calls.append((pos,n))
        if result is None:
            raise err
        return result
    try:
        read(broken,7,5,[(8,b'!')])
    except (EOFError, OSError) as exc:
        assert (exc is err if result is None else isinstance(exc, EOFError))
        assert calls == [(7,1)]
    else:
        assert False
""",
        ),
        _issue(
            "build-frontier",
            "schedule builds by reconsidering declaration priority after each completion",
            "Do not finish an entire ready batch before reconsidering declaration priority",
            "graph maps job names to lists of prerequisites, possibly repeated. ready returns "
            "all unfinished jobs whose dependencies are in the done set, in dict order. plan "
            "repeatedly completes the first ready job and returns the ordered list. Before "
            "scheduling raise KeyError(name) for the first undeclared prerequisite in input "
            "order. On deadlock raise ValueError(tuple of all unfinished names in declaration "
            "order), including blocked dependents. Leave inputs intact.",
            (
                "frontier",
                """def ready(graph, done):
    return sorted(job for job, deps in graph.items() if not deps and job not in done)
""",
                """def ready(graph, done):
    return [job for job, deps in graph.items()
            if job not in done and done.issuperset(deps)]
""",
            ),
            (
                "builder",
                """from frontier import ready

def plan(graph):
    return ready(graph, set())
""",
                """from frontier import ready

def plan(graph):
    for deps in graph.values():
        for name in deps:
            if name not in graph:
                raise KeyError(name)
    order, done = [], set()
    while len(order) < len(graph):
        jobs = ready(graph, done)
        if not jobs:
            raise ValueError(tuple(job for job in graph if job not in done))
        order.append(jobs[0])
        done.add(jobs[0])
    return order
""",
            ),
            """from frontier import ready
from builder import plan
graph = {'link':['obj'], 'obj':[], 'docs':[]}
assert plan(graph) == ['obj','link','docs']
assert ready(graph, {'obj'}) == ['link','docs']
""",
            """shared = ['a','a']
graph = {'z':shared,'t':shared,'a':[],'b':[]}
done = {'a'}
assert ready(graph,done) == ['z','t','b'] and done == {'a'}
assert plan(graph) == ['a','z','t','b'] and plan({}) == []
assert list(graph) == ['z','t','a','b'] and graph['z'] is graph['t'] is shared
assert shared == ['a','a']
for g, kind, arg in [({'z':['a'],'a':['b'],'ok':[],'b':['a']},ValueError,('z','a','b')),
                     ({'x':['x']},ValueError,('x',)),
                     ({'x':['x'],'y':['z','b']},KeyError,'z')]:
    try:
        plan(g)
    except kind as exc:
        assert exc.args == (arg,)
    else:
        assert False
""",
        ),
        _issue(
            "glob-policy",
            "apply the last matching path rule with whole-segment wildcards",
            "Never stop at the first matching path rule or match partial segments",
            "matches(pattern,path) compares entire slash-separated relative strings, empty "
            "string means zero segments. Segments are nonempty. Only whole '*' (one segment) "
            "and '**' (zero or more) are special; all other segments are literal and case "
            "sensitive. allowed consumes (pattern,bool) rules in order, last match wins, "
            "default False. Support multiple globstars without exponential search.",
            (
                "pathspec_local",
                """def matches(pattern, path):
    return pattern == path or pattern == '**'
""",
                """def matches(pattern, path):
    parts = path.split('/') if path else []
    ends = {0}
    for token in (pattern.split('/') if pattern else []):
        if not ends:
            return False
        if token == '**':
            ends = set(range(min(ends), len(parts)+1))
        else:
            ends = {i+1 for i in ends if i < len(parts) and token in ('*',parts[i])}
    return len(parts) in ends
""",
            ),
            (
                "access_rules",
                """from pathspec_local import matches

def allowed(path, rules):
    for pattern, flag in rules:
        if matches(pattern, path):
            return flag
    return False
""",
                """from pathspec_local import matches

def allowed(path, rules):
    result = False
    for pattern, flag in rules:
        if matches(pattern, path):
            result = flag
    return result
""",
            ),
            """from pathspec_local import matches
from access_rules import allowed
assert matches('src/**/x','src/x')
assert not allowed('src/tmp',[('**',True),('src/*',False)])
""",
            """for pattern, path, want in [('', '', True), ('**/**','', True), ('*','', False),
        ('a/*','a/x/y',False), ('**/a/**/b','a/b/a/y/b',True),
        ('a*/[x]','abc/x',False), ('a*/[x]','a*/[x]',True), ('A','a',False),
        ('**/z','z/y',False), ('**/'*16 + 'b', 'a/'*18+'a',False)]:
    assert matches(pattern,path) is want
rules = [('**',False), ('**/x',True), ('y',False)]
assert allowed('x',iter(rules)) is True and allowed('x',[]) is False
err = LookupError()
def broken():
    yield '**', True
    raise err
try:
    allowed('x',broken())
except LookupError as exc:
    assert exc is err
else:
    assert False
""",
        ),
        _issue(
            "peak-meter",
            "bill concurrent leases at the highest active rate only",
            "Do not add overlapping rates or charge gaps between leases",
            "Each (start,end,rate) lease covers integer timestamps in [start,end), start <= "
            "end and positive integer rate. bands returns sorted (start,end,peak) tuples for "
            "covered time only, coalescing touching equal peaks. invoice returns (total cost, "
            "covered duration) using duration times peak. Accept unsorted one-pass iterables "
            "including duplicates; work must be independent of timestamp span.",
            (
                "tariff",
                """def bands(leases):
    return sorted(leases)
""",
                """def bands(leases):
    rows = list(leases)
    cuts = sorted({t for start,end,_ in rows for t in (start,end)})
    result = []
    for a,b in zip(cuts,cuts[1:]):
        peak = max((p for s,e,p in rows if s <= a < e), default=0)
        if not peak:
            continue
        if result and result[-1][1:] == (a,peak):
            a = result.pop()[0]
        result.append((a,b,peak))
    return result
""",
            ),
            (
                "meter",
                """from tariff import bands

def invoice(leases):
    rows = bands(leases)
    return sum((e-s)*p for s,e,p in rows), rows[-1][1]-rows[0][0]
""",
                """from tariff import bands

def invoice(leases):
    cost = duration = 0
    for s,e,p in bands(leases):
        cost += (e-s)*p
        duration += e-s
    return cost, duration
""",
            ),
            """from tariff import bands
from meter import invoice
rows = [(0,5,2),(2,4,4)]
assert invoice(rows) == (14,5)
assert bands(rows) == [(0,2,2),(2,4,4),(4,5,2)]
""",
            """rows = [(2,7,3),(-4,0,3),(0,2,3),(2,7,3),(3,3,10),(9,11,3),(1,6,1)]
assert bands(iter(rows)) == [(-4,7,3),(9,11,3)]
assert invoice(iter(rows)) == (39,13)
assert bands([(3,3,1)]) == [] and invoice([]) == (0,0)
n = 10**15
assert invoice([(-n,n,2), (0,1,7)]) == (4*n+5,2*n)
assert bands([(1,8,1),(2,6,4),(4,7,4),(4,5,9)]) == [
    (1,2,1),(2,4,4),(4,5,9),(5,7,4),(7,8,1)]
""",
        ),
        _issue(
            "ballot-transfer",
            "recount transferable ballots after every elimination",
            "Do not discard ballots just because their first choice was eliminated",
            "active is a list of distinct candidate names. count returns a dict including "
            "zeros, crediting each ranked list to its first active choice, ignoring exhausted "
            "ballots. elect returns (winner, list of independent count dicts), stopping after "
            "recording a strict majority of non-exhausted votes or a single survivor. "
            "Otherwise remove one lowest scorer, latest in active order on ties. With no "
            "candidates return (None, []). Ballots may be a one-pass iterable of lists. "
            "Preserve all input lists.",
            (
                "tally",
                """def count(active, ballots):
    return {name: sum(b[:1] == [name] for b in ballots) for name in active}
""",
                """def count(active, ballots):
    votes = dict.fromkeys(active, 0)
    for ballot in ballots:
        for name in ballot:
            if name in votes:
                votes[name] += 1
                break
    return votes
""",
            ),
            (
                "runoff",
                """from tally import count

def elect(active, ballots):
    votes = count(active, ballots)
    return max(votes, key=votes.get), [votes]
""",
                """from tally import count

def elect(active, ballots):
    live, rows, history = active[:], list(ballots), []
    while live:
        votes = count(live, rows)
        history.append(votes)
        top = max(live, key=votes.get)
        if len(live) == 1 or 2*votes[top] > sum(votes.values()):
            return top, history
        live.remove(min(reversed(live), key=votes.get))
    return None, []
""",
            ),
            """from tally import count
from runoff import elect
rows = [['a'],['b'],['c','b']]
assert elect(['a','b','c'], rows) == ('b',[{'a':1,'b':1,'c':1},{'a':1,'b':2}])
assert count(['b'],rows) == {'b':2}
""",
            """names = ['z','a','x']
rows = [[], ['q','x','x'], ['a','z'], ['z'], ['x'], ['q']]
assert count(names,iter(rows)) == {'z':1,'a':1,'x':2}
w, history = elect(names,iter(rows))
assert w == 'z' and history == [{'z':1,'a':1,'x':2},{'z':2,'x':2},{'z':2}]
history[-1]['z'] = 0
assert history[1]['z'] == 2 and names == ['z','a','x']
assert rows == [[], ['q','x','x'], ['a','z'], ['z'], ['x'], ['q']]
assert elect(names,[[],['q'],['x']]) == ('x',[{'z':0,'a':0,'x':1}])
assert elect(['z','a'],[]) == ('z',[{'z':0,'a':0},{'z':0}])
assert elect([],rows) == (None,[])
""",
        ),
        _issue(
            "editor-anchors",
            "translate all caret positions from original coordinates in a simultaneous edit",
            "Do not interpret later edit offsets in already modified text",
            "Edits are sorted (start,end,replacement) tuples replacing original text[start:end], "
            "with valid bounds, strictly separated (previous end < next start). move returns "
            "one translated caret: positions in the closed interval [start,end], including "
            "at an insertion, snap to the left edge of the replacement for bias 'left', "
            "right edge for 'right'. Others shift by preceding length changes. apply returns "
            "(new string, list of translated positions) for (position,bias) pairs in input "
            "order. Both inputs may be one-pass iterables. Use Python string indices.",
            (
                "anchors",
                """def move(position, bias, edits):
    return position + sum(len(t)-(b-a) for a,b,t in edits if b <= position)
""",
                """def move(position, bias, edits):
    shift = 0
    for a,b,t in edits:
        if position < a:
            break
        if position <= b:
            return a + shift + (len(t) if bias == 'right' else 0)
        shift += len(t) - (b-a)
    return position + shift
""",
            ),
            (
                "editor",
                """from anchors import move

def apply(text, edits, carets):
    for a,b,t in edits:
        text = text[:a] + t + text[b:]
    return text, [move(p,bias,edits) for p,bias in carets]
""",
                """from anchors import move

def apply(text, edits, carets):
    edits = list(edits)
    for a,b,t in reversed(edits):
        text = text[:a] + t + text[b:]
    return text, [move(p,bias,edits) for p,bias in carets]
""",
            ),
            """from anchors import move
from editor import apply
edits = [(1,1,'++'),(3,4,'')]
assert apply('abcd', edits, [(1,'left'),(4,'right')]) == ('a++bc',[1,5])
assert move(1,'right',edits) == 3
""",
            """edits = [(0,2,'é'),(3,5,'XYZ'),(6,6,'!')]
points = [(p,b) for p in range(7) for b in ('left','right')]
want = [0,1,0,1,0,1,2,5,2,5,2,5,6,7]
assert apply('123456',iter(edits),iter(points)) == ('é3XYZ6!',want)
assert [move(p,b,iter(edits)) for p,b in points] == want
assert apply('αβγ', [(0,1,'')], [(3,'right'),(0,'left'),(2,'left')]) == ('βγ',[2,0,1])
assert apply('',[],[(0,'right')]) == ('',[0])
""",
        ),
        _issue(
            "dma-wrap",
            "drain a circular byte buffer through bounded contiguous writes",
            "Never cross the ring boundary in one write or skip an unwritten suffix",
            "segments returns a list of (index,length) chunks for count consecutive bytes "
            "from start modulo capacity, greedily taking up to limit without wrapping within "
            "a chunk. Positive capacity and limit, valid start, 0 <= count <= capacity. "
            "drain snapshots the bytearray at entry, sends each chunk as bytes, retrying "
            "only its remaining suffix on short writes. Return total accepted on completion "
            "or first zero. Reject write results other than built-in ints in [0,offered] "
            "with ValueError. Stop immediately on errors and preserve exception identity.",
            (
                "ring_span",
                """def segments(capacity, start, count, limit):
    return [(start,count)]
""",
                """def segments(capacity, start, count, limit):
    out = []
    while count:
        n = min(limit, capacity-start, count)
        out.append((start,n))
        start = (start+n) % capacity
        count -= n
    return out
""",
            ),
            (
                "dma",
                """from ring_span import segments

def drain(buf, start, count, limit, write):
    return sum(write(bytes(buf[i:i+n])) for i,n in segments(len(buf),start,count,limit))
""",
                """from ring_span import segments

def drain(buf, start, count, limit, write):
    data = bytes(buf)
    total = 0
    for i,n in segments(len(data), start, count, limit):
        chunk = data[i:i+n]
        while chunk:
            used = write(chunk)
            if type(used) is not int or not 0 <= used <= len(chunk):
                raise ValueError
            if not used:
                return total
            total += used
            chunk = chunk[used:]
    return total
""",
            ),
            """from ring_span import segments
from dma import drain
assert segments(6,4,5,2) == [(4,2),(0,2),(2,1)]
assert drain(bytearray(b'abcdef'),4,5,2,len) == 5
""",
            """assert segments(5,4,5,3) == [(4,1),(0,3),(3,1)]
buf = bytearray(b'abcdef')
calls = []
def short(data):
    assert type(data) is bytes
    calls.append(data)
    buf[:] = b'xxxxxx'
    return 1 if len(calls) < 4 else 0
assert drain(buf,3,6,4,short) == 3
assert drain(buf,0,0,2,short) == 0
assert calls == [b'def',b'ef',b'f',b'abc']
err = OSError()
for value in (True, 1.0, None, -1, 3, err):
    calls.clear()
    def broken(data):
        calls.append(data)
        if value is err:
            raise err
        return value
    try:
        drain(buf,0,6,2,broken)
    except (ValueError,OSError) as exc:
        assert (exc is err if value is err else isinstance(exc, ValueError))
        assert calls == [b'xx']
    else:
        assert False
""",
        ),
        _issue(
            "outline-graft",
            "move an existing subtree by identity using the pre-move insertion gap",
            "Do not clone moved nodes or reinterpret the insertion gap after removal",
            "A tree node is a dict with a children list. locate returns (parent,index) for "
            "the exact target below root, None for root or absent. graft moves a non-root "
            "node before child gap of dest (len means append), preserving every node and "
            "list identity. If source is an earlier sibling of that gap, adjust after "
            "removal. Raise ValueError before mutation for absent nodes, moving root, "
            "destination at or below source, or integer gap outside [0,len(dest children)].",
            (
                "outline",
                """def locate(root, target):
    for i, child in enumerate(root['children']):
        if child == target:
            return root, i
    return None
""",
                """def locate(root, target):
    for i, child in enumerate(root['children']):
        if child is target:
            return root, i
        found = locate(child, target)
        if found is not None:
            return found
    return None
""",
            ),
            (
                "tree_edit",
                """from outline import locate

def graft(root, source, dest, gap):
    parent, index = locate(root, source)
    parent['children'].pop(index)
    dest['children'].insert(gap, source)
""",
                """from outline import locate

def graft(root, source, dest, gap):
    found = locate(root, source)
    if not found or (dest is not root and not locate(root, dest)):
        raise ValueError
    if source is dest or locate(source, dest) or not 0 <= gap <= len(dest['children']):
        raise ValueError
    parent, index = found
    if parent is dest and index < gap:
        gap -= 1
    parent['children'].pop(index)
    dest['children'].insert(gap, source)
""",
            ),
            """from outline import locate
from tree_edit import graft
def node(*children):
    return {'children':list(children)}
a,b,c = node(),node(),node()
root = node(a,b,c)
graft(root,a,root,2)
assert root['children'][1] is a
assert locate(root,c) == (root,2)
""",
            """assert locate(root,node()) is None and locate(root,root) is None
kids, branch = root['children'], b['children']
graft(root,c,b,0)
assert root['children'] is kids and b['children'] is branch
parent, idx = locate(root,c)
assert parent is b and idx == 0 and branch[0] is c
for src,dst,gap in [(b,c,0),(b,b,0),(root,a,0),(node(),a,0),(a,node(),0),(a,b,2),(c,root,-1)]:
    try:
        graft(root,src,dst,gap)
    except ValueError:
        assert root['children'] is kids and b['children'] is branch
        assert len(kids) == 2 and kids[0] is b and kids[1] is a
        assert len(branch) == 1 and branch[0] is c and not a['children'] and not c['children']
    else:
        assert False
graft(root,c,root,2)
assert not branch and kids[2] is c
""",
        ),
        _issue(
            "lazy-interleave",
            "merge sorted feeds lazily with a stable left-first tie break",
            "Never prefetch beyond one head per feed or take right before left on ties",
            "heads yields (key(item),item) pairs from one iterable, evaluating key once "
            "per pulled item. merge yields the original items from two ascending iterables, "
            "comparing keys with < only. Neither generator pulls at construction. On first "
            "demand pull left then right, thereafter refill only the winning feed and only "
            "on next demand. Key even the remaining tail. Propagate input or key failures "
            "unchanged and immediately; payloads need not support comparison.",
            (
                "decorated",
                """def heads(items, key):
    return iter([(key(x), x) for x in items])
""",
                """def heads(items, key):
    for item in items:
        yield key(item), item
""",
            ),
            (
                "interleave",
                """from decorated import heads

def merge(left, right, key):
    pairs = list(heads(left,key)) + list(heads(right,key))
    return (x for k,x in sorted(pairs))
""",
                """from decorated import heads

def merge(left, right, key):
    a, b = heads(left,key), heads(right,key)
    x = next(a, None)
    y = next(b, None)
    while x is not None or y is not None:
        if x is None or (y is not None and y[0] < x[0]):
            yield y[1]
            y = next(b, None)
        else:
            yield x[1]
            x = next(a, None)
""",
            ),
            """from decorated import heads
from interleave import merge
seen = []
def key(x):
    seen.append(x)
    return x
stream = merge([1,3],[2,4],key)
assert not seen
assert next(stream) == 1 and seen == [1,2]
assert list(stream) == [2,3,4]
""",
            """seen.clear()
it = heads(iter([0,1]),key)
assert not seen and next(it) == (0,0) and seen == [0]
class Rank:
    def __init__(self,n):
        self.n = n
    def __lt__(self,other):
        return self.n < other.n
    def __eq__(self,other):
        raise AssertionError
x,y,z,t = {},{},{},{}
seen.clear()
def rank(v):
    seen.append(v)
    return Rank(int(v is t))
it = merge(iter([x,y]), iter([z,t]), rank)
assert next(it) is x and len(seen) == 2 and seen[0] is x and seen[1] is z
assert next(it) is y and len(seen) == 3 and seen[-1] is y
assert next(it) is z and len(seen) == 3
assert next(it) is t and len(seen) == 4 and seen[-1] is t
assert list(it) == [] and list(merge([],[],key)) == []
pulled = []
def feed(values):
    for v in values:
        pulled.append(v)
        yield v
stream = merge(feed([2,4]), feed([1,3]), key)
assert not pulled and next(stream) == 1 and pulled == [2,1]
assert next(stream) == 2 and pulled == [2,1,3]
assert next(stream) == 3 and pulled == [2,1,3,4]
err = LookupError()
def broken():
    yield 1
    raise err
def bad(v):
    raise err
for it, expected in [(merge(broken(),[2,3],key), [1,2]), (merge([], [None], bad), [])]:
    seen.clear()
    try:
        list(it)
    except LookupError as exc:
        assert exc is err and seen == expected
    else:
        assert False
""",
        ),
    ]
