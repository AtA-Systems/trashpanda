"""Independent paired maintenance issues. Source and checks are WASI guest data."""

from .ms8_cases import Case


def _issue(key, direct, negative, contract, first, second, public, hidden):
    modules = first, second
    return Case(
        key="ha-" + key,
        plain=direct + "\n" + contract,
        negative=negative + "\n" + contract,
        files={name: old.strip() for name, old, new in modules},
        public=public.strip(),
        hidden=hidden.strip(),
        solution={name: new.strip() for name, old, new in modules},
    )


def cases():
    return (
        _issue(
            "listeners",
            "Make one-shot listeners safe during nested broadcasts.",
            "Do not deliver a one-shot listener twice during nested broadcasts.",
            "A bus is a dict mapping unique registration IDs to (callback, once_flag). "
            "claim(bus, key) returns the live callback or None, consuming a one-shot immediately. "
            "emit snapshots IDs in insertion order but claims each just before calling it with value. "
            "Honor cancellations; new IDs wait for a subsequent emit (including nested emits). "
            "Return callback results in order. Propagate errors and leave unvisited listeners alone.",
            (
                "listeners",
                """
def claim(bus, key):
    return bus[key][0]
""",
                """
def claim(bus, key):
    item = bus.get(key)
    if item is None:
        return None
    fn, once = item
    if once:
        del bus[key]
    return fn
""",
            ),
            (
                "broadcast",
                """
from listeners import claim

def emit(bus, value):
    return [claim(bus, k)(value) for k in bus]
""",
                """
from listeners import claim

def emit(bus, value):
    results = []
    for k in list(bus):
        fn = claim(bus, k)
        if fn is not None:
            results.append(fn(value))
    return results
""",
            ),
            """
from broadcast import emit
bus = {1: (str, True)}
assert emit(bus, 3) == ['3'] and not bus
""",
            """
from listeners import claim
assert claim({}, 0) is None
def outer(x):
    bus.pop(2)
    bus[4] = (str, False)
    return emit(bus, x+1)
bus.update({1:(outer,True), 2:(str,False), 3:(int,True)})
assert emit(bus, 4) == [[5, '5']] and list(bus) == [4]
def broken(x):
    raise ValueError
bus = {0:(broken,True), 1:(str,True)}
try:
    emit(bus, 1)
except ValueError:
    assert list(bus) == [1]
else:
    assert False
""",
        ),
        _issue(
            "savepoint",
            "Restore account bindings on rejected edits.",
            "Do not leak account bindings from rejected edits.",
            "restore(accounts, snapshot) resets the existing dict to the exact shallow bindings "
            "and order of a separate snapshot. edit takes a fresh savepoint per call, invokes "
            "change(accounts), and returns its result. Only literal False or a raised exception "
            "rolls back this call, including any nested successes. Re-raise after rollback.",
            (
                "balances",
                """
def restore(accounts, snapshot):
    accounts.update(snapshot)
""",
                """
def restore(accounts, snapshot):
    accounts.clear()
    accounts.update(snapshot)
""",
            ),
            (
                "posting",
                """
from balances import restore

def edit(accounts, change):
    before = accounts.copy()
    result = change(accounts)
    if result is None:
        restore(accounts, before)
    return result
""",
                """
from balances import restore

def edit(accounts, change):
    before = accounts.copy()
    try:
        result = change(accounts)
    except BaseException:
        restore(accounts, before)
        raise
    if result is False:
        restore(accounts, before)
    return result
""",
            ),
            """
from posting import edit
a = {'cash': 4}
def reject(d):
    d['fee'] = 1
    return False
assert edit(a, reject) is False and a == {'cash':4}
""",
            """
assert edit(a, lambda d: d.update(x=1) or 0) == 0 and a['x'] == 1
marker = []
a['ref'] = marker
err = LookupError()
def fail(d):
    del d['cash']
    assert edit(d, reject) is False and 'cash' not in d and 'fee' not in d
    edit(d, lambda inner: inner.update(y=2))
    assert d['y'] == 2
    raise err
try:
    edit(a, fail)
except LookupError as e:
    assert e is err
else:
    assert False
assert list(a) == ['cash','x','ref'] and a['ref'] is marker and a['cash'] == 4
""",
        ),
        _issue(
            "fixtures",
            "Unwind acquired fixtures even on partial startup.",
            "Do not strand acquired fixtures on partial startup.",
            "run calls zero-argument factories in order until failure; each returns a cleanup "
            "callback. After complete acquisition call body() and preserve its result. On every "
            "exit call release on the acquired stack. release pops and calls all cleanups LIFO, "
            "returning the first exception object or None. Startup/body errors take precedence; "
            "otherwise raise the first cleanup error. Errors here are Exception subclasses.",
            (
                "unwind",
                """
def release(stack):
    for close in stack:
        close()
""",
                """
def release(stack):
    first = None
    while stack:
        try:
            stack.pop()()
        except Exception as error:
            if first is None:
                first = error
    return first
""",
            ),
            (
                "fixtures",
                """
from unwind import release

def run(factories, body):
    stack = [open_one() for open_one in factories]
    result = body()
    release(stack)
    return result
""",
                """
from unwind import release

def run(factories, body):
    stack = []
    try:
        for acquire in factories:
            stack.append(acquire())
        result = body()
    finally:
        error = release(stack)
    if error is not None:
        raise error
    return result
""",
            ),
            """
from fixtures import run
log = []
def fixture(n):
    return lambda: lambda: log.append(n)
assert run([fixture(1), fixture(2)], lambda: 8) == 8
assert log == [2,1]
""",
            """
from unwind import release
bad = ValueError()
def broken():
    raise bad
stack = [fixture(3)(), broken]
assert release(stack) is bad and not stack and log[-1] == 3
other = RuntimeError()
def stop():
    raise other
for factories, body, expected in [([fixture(4),lambda:broken,stop],lambda:log.append(9),other), ([fixture(4),lambda:broken],stop,other), ([fixture(4),lambda:stop,lambda:broken],lambda:1,bad)]:
    log.clear()
    try:
        run(factories,body)
    except Exception as e:
        assert e is expected and log == [4]
    else:
        assert False
""",
        ),
        _issue(
            "redraw",
            "Keep redraw requests made during a render for the next frame.",
            "Do not lose redraw requests made during a render.",
            "mark(pending, widget, region) accumulates region names in a set per widget in a "
            "dict. frame(state, paint) uses state keys pending and busy (initially False). "
            "Detach all current requests before painting once per widget in first-mark order "
            "with (widget, frozenset of regions). Preserve pending dict identity. Return count; "
            "nested frames return zero without work. On paint error discard the remaining detached "
            "batch, keep new requests, reset busy and propagate.",
            (
                "damage",
                """
def mark(pending, widget, region):
    pending[widget] = {region}
""",
                """
def mark(pending, widget, region):
    pending.setdefault(widget, set()).add(region)
""",
            ),
            (
                "display",
                """
from damage import mark

def frame(state, paint):
    pending = state['pending']
    for widget, regions in list(pending.items()):
        paint(widget, regions)
    count = len(pending)
    pending.clear()
    return count
""",
                """
from damage import mark

def frame(state, paint):
    if state['busy']:
        return 0
    pending = state['pending']
    batch = list(pending.items())
    pending.clear()
    state['busy'] = True
    try:
        for widget, regions in batch:
            paint(widget, frozenset(regions))
        return len(batch)
    finally:
        state['busy'] = False
""",
            ),
            """
from damage import mark
from display import frame
p = {}
s = dict(pending=p,busy=False)
mark(p,'map','top')
mark(p,'map','left')
out = []
assert frame(s, lambda w,r: out.append((w,r))) == 1
assert out == [('map',{'left','top'})] and not p
""",
            """
mark(p,1,'a')
def repaint(w,r):
    assert isinstance(r,frozenset) and not p
    mark(p,w,'b')
    assert frame(s,lambda *_:None) == 0
assert frame(s,repaint) == 1 and s['pending'] is p and p == {1:{'b'}}
mark(p,0,'c')
def crash(w,r):
    assert w == 1
    mark(p,0,'d')
    raise OSError
try:
    frame(s,crash)
except OSError:
    assert not s['busy'] and p == {0:{'d'}}
else:
    assert False
""",
        ),
        _issue(
            "leases",
            "Protect replacement leases from stale timeout callbacks.",
            "Do not let stale timeout callbacks revoke replacement leases.",
            "grant(table, name, owner) installs and returns a fresh token dict with only an "
            "owner field. revoke removes only that exact current token and returns whether it "
            "did so. arm installs a lease and returns a zero-argument timeout. A winning timeout "
            "removes first, calls notify(name, owner), then returns True; stale or repeated calls "
            "return False silently. Propagate notification errors without restoring the lease.",
            (
                "leases",
                """
def grant(table, name, owner):
    table[name] = {'owner': owner}
    return table[name]

def revoke(table, name, token):
    if table.get(name) == token:
        del table[name]
        return True
    return False
""",
                """
def grant(table, name, owner):
    table[name] = {'owner': owner}
    return table[name]

def revoke(table, name, token):
    if name not in table or table[name] is not token:
        return False
    del table[name]
    return True
""",
            ),
            (
                "expiry",
                """
from leases import grant, revoke

def arm(table, name, owner, notify):
    token = grant(table, name, owner)
    def timeout():
        notify(name, owner)
        return revoke(table, name, token)
    return timeout
""",
                """
from leases import grant, revoke

def arm(table, name, owner, notify):
    token = grant(table, name, owner)
    def timeout():
        if not revoke(table, name, token):
            return False
        notify(name, owner)
        return True
    return timeout
""",
            ),
            """
from expiry import arm
t = {}
seen = []
f = arm(t,'port',7,lambda *args:seen.append(args))
assert f() is True and f() is False and seen == [('port',7)]
""",
            """
from leases import grant,revoke
old = arm(t,'x',0,lambda *a:seen.append(a))
new = grant(t,'x',0)
assert old() is False and t['x'] is new and len(seen)==1
assert not revoke(t,'x',dict(new))
def replace(k,v):
    assert k not in t and timeout() is False
    grant(t,k,v)
    raise LookupError
timeout = arm(t,'x',1,replace)
try:
    timeout()
except LookupError:
    assert t['x'] == {'owner':1} and timeout() is False
else:
    assert False
""",
        ),
        _issue(
            "spool",
            "Resume spooled writes at the first unacknowledged byte.",
            "Do not replay acknowledged bytes after a short spooled write.",
            "consume(chunks, n) removes exactly n leading bytes in place across a list of "
            "nonempty bytes chunks, preserving remaining boundaries. Raise ValueError before "
            "mutation for integer counts outside 0..total. flush repeatedly offers the joined "
            "remaining bytes to send, which returns an integer count. Commit each valid count "
            "immediately, stop on zero or empty, and return total sent this call. Propagate "
            "errors including invalid counts, retaining prior progress.",
            (
                "chunks",
                """
def consume(chunks, n):
    if n:
        chunks.pop(0)
""",
                """
def consume(chunks, n):
    if not 0 <= n <= sum(map(len, chunks)):
        raise ValueError(n)
    while n:
        part = chunks[0]
        if n < len(part):
            chunks[0] = part[n:]
            break
        n -= len(chunks.pop(0))
""",
            ),
            (
                "spool",
                """
from chunks import consume

def flush(chunks, send):
    n = send(b''.join(chunks))
    consume(chunks, n)
    return n
""",
                """
from chunks import consume

def flush(chunks, send):
    total = 0
    while chunks:
        n = send(b''.join(chunks))
        if n == 0:
            break
        consume(chunks, n)
        total += n
    return total
""",
            ),
            """
from spool import flush
q = [b'ab',b'cd']
counts = iter([3,0])
assert flush(q,lambda data:next(counts)) == 3 and q == [b'd']
""",
            """
from chunks import consume
for n in (-1,5):
    q = [b'a',b'bc',b'd']
    try:
        consume(q,n)
    except ValueError:
        assert q == [b'a',b'bc',b'd']
    else:
        assert False
consume(q,0)
calls = []
def send(data):
    calls.append(data)
    if len(calls)==2:
        raise OSError
    return 2
try:
    flush(q,send)
except OSError:
    assert calls == [b'abcd',b'cd'] and q == [b'c',b'd']
else:
    assert False
assert flush(q,lambda data:1)==2 and not q
assert flush(q,lambda data:1/0)==0
""",
        ),
        _issue(
            "trace",
            "Restore the caller’s trace tag after scoped work.",
            "Do not leak a scoped trace tag into the caller.",
            "bind(context, tag) sets the trace key in a dict and returns a zero-argument undo "
            "that restores its prior presence and object exactly once, ignoring later undo calls. "
            "scoped binds for the duration of work(), including nested scopes, and returns its "
            "result or propagates its error. Preserve all unrelated mutations. Undo in LIFO order.",
            (
                "tags",
                """
def bind(context, tag):
    context['trace'] = tag
    return lambda: context.pop('trace', None)
""",
                """
def bind(context, tag):
    present = 'trace' in context
    old = context.get('trace')
    context['trace'] = tag
    active = True
    def undo():
        nonlocal active
        if not active:
            return
        active = False
        if present:
            context['trace'] = old
        else:
            context.pop('trace', None)
    return undo
""",
            ),
            (
                "tracing",
                """
from tags import bind

def scoped(context, tag, work):
    undo = bind(context, tag)
    result = work()
    undo()
    return result
""",
                """
from tags import bind

def scoped(context, tag, work):
    undo = bind(context, tag)
    try:
        return work()
    finally:
        undo()
""",
            ),
            """
from tracing import scoped
ctx = {'trace':'parent'}
assert scoped(ctx,'child',lambda:ctx['trace']) == 'child'
assert ctx == {'trace':'parent'}
""",
            """
from tags import bind
ctx = {}
undo = bind(ctx,None)
assert ctx == {'trace':None}
undo()
assert not ctx
ctx['trace'] = None
undo()
assert ctx == {'trace':None}
obj = []
def inner():
    ctx['extra'] = ctx.pop('trace')
    raise KeyError
def outer():
    try:
        scoped(ctx,0,inner)
    except KeyError:
        assert ctx['trace'] is obj
        raise
try:
    scoped(ctx,obj,outer)
except KeyError:
    assert ctx == {'trace':None,'extra':0}
else:
    assert False
""",
        ),
        _issue(
            "mirrors",
            "Distinguish failed mirror probes from successful falsey replies.",
            "Do not mistake successful falsey mirror replies for failures.",
            "probe(fetch, endpoint) returns (True, reply) or (False, exception object) for "
            "OSError including subclasses. audit snapshots the endpoints before fetching and "
            "returns (successes, failures), each an ordered list of (endpoint, payload) pairs. "
            "Probe every occurrence once, including duplicates. Other exceptions abort immediately.",
            (
                "probe",
                """
def probe(fetch, endpoint):
    try:
        return True, fetch(endpoint)
    except Exception as error:
        return False, str(error)
""",
                """
def probe(fetch, endpoint):
    try:
        return True, fetch(endpoint)
    except OSError as error:
        return False, error
""",
            ),
            (
                "mirrors",
                """
from probe import probe

def audit(endpoints, fetch):
    good, bad = {}, {}
    for name in endpoints:
        ok, value = probe(fetch, name)
        (good if ok and value else bad)[name] = value
    return list(good.items()), list(bad.items())
""",
                """
from probe import probe

def audit(endpoints, fetch):
    good, bad = [], []
    for name in list(endpoints):
        ok, value = probe(fetch, name)
        (good if ok else bad).append((name, value))
    return good, bad
""",
            ),
            """
from mirrors import audit
assert audit(['a','a'],lambda name:None) == ([('a',None),('a',None)],[])
""",
            """
from probe import probe
error = TimeoutError()
def down(name):
    raise error
assert probe(down,0) == (False,error)
names = ['x','x','y']
visited = []
def fetch(name):
    names.clear()
    visited.append(name)
    if len(visited)==1:
        raise error
    return error if name=='y' else 0
assert audit(names,fetch) == ([('x',0),('y',error)],[('x',error)])
assert visited == ['x','x','y']
def invalid(name):
    visited.append(name)
    raise ValueError
try:
    audit([1,2],invalid)
except ValueError:
    assert visited[-1] == 1
else:
    assert False
""",
        ),
        _issue(
            "shutdown",
            "Defer channel teardown until the last active handler leaves.",
            "Do not tear down a channel while handlers are active.",
            "A channel dict starts with depth 0, phase open and a zero-argument close callback. "
            "stop changes open to draining and is repeatable. settle closes only a draining "
            "channel at depth zero, setting phase closed before invoking close exactly once. "
            "dispatch rejects non-open channels with RuntimeError; otherwise count the active "
            "handler across nested dispatches, return handler() result and settle on every exit. "
            "Use normal finally exception precedence. All callbacks may reenter.",
            (
                "channel",
                """
def settle(ch):
    if ch['phase'] == 'draining':
        ch['close']()
        ch['phase'] = 'closed'

def stop(ch):
    ch['phase'] = 'draining'
    settle(ch)
""",
                """
def settle(ch):
    if ch['phase'] == 'draining' and not ch['depth']:
        ch['phase'] = 'closed'
        ch['close']()

def stop(ch):
    if ch['phase'] == 'open':
        ch['phase'] = 'draining'
    settle(ch)
""",
            ),
            (
                "handlers",
                """
from channel import settle

def dispatch(ch, handler):
    ch['depth'] += 1
    result = handler()
    ch['depth'] -= 1
    settle(ch)
    return result
""",
                """
from channel import settle

def dispatch(ch, handler):
    if ch['phase'] != 'open':
        raise RuntimeError('not open')
    ch['depth'] += 1
    try:
        return handler()
    finally:
        ch['depth'] -= 1
        settle(ch)
""",
            ),
            """
from channel import stop
from handlers import dispatch
log = []
ch = dict(depth=0,phase='open',close=lambda:log.append('close'))
def work():
    stop(ch)
    log.append('done')
    return 1
assert dispatch(ch,work)==1 and log == ['done','close']
""",
            """
def denied():
    try:
        dispatch(ch,lambda:None)
    except RuntimeError:
        return
    assert False
denied()
def close():
    assert ch['phase']=='closed' and ch['depth']==0
    stop(ch)
    log.append('final')
ch = dict(depth=0,phase='open',close=close)
def nested():
    dispatch(ch,lambda:stop(ch))
    assert ch['depth']==1 and ch['phase']=='draining'
    denied()
    raise KeyError
try:
    dispatch(ch,nested)
except KeyError:
    stop(ch)
    assert log == ['done','close','final']
else:
    assert False
""",
        ),
        _issue(
            "quorum",
            "Finalize a review once distinct approvals reach quorum.",
            "Do not finalize a review on duplicate approvals or finalize twice.",
            "record(votes, user, yes) replaces that user’s boolean vote in a dict and returns "
            "the number of current approvals. submit operates on a review dict with votes, "
            "positive limit and done initially False. Ignore submissions after completion. "
            "On reaching limit mark done before calling publish with a tuple of approving IDs "
            "in first-vote order. Return True only for the triggering submission, otherwise "
            "False. Propagate publication failure without reopening.",
            (
                "ballot",
                """
def record(votes, user, yes):
    votes[user] = yes
    return len(votes)
""",
                """
def record(votes, user, yes):
    votes[user] = yes
    return sum(votes.values())
""",
            ),
            (
                "review",
                """
from ballot import record

def submit(review, user, yes, publish):
    votes = review['votes']
    if record(votes, user, yes) >= review['limit']:
        publish(tuple(votes))
        review['done'] = True
        return True
    return False
""",
                """
from ballot import record

def submit(review, user, yes, publish):
    if review['done']:
        return False
    votes = review['votes']
    if record(votes, user, yes) < review['limit']:
        return False
    review['done'] = True
    publish(tuple(k for k, approved in votes.items() if approved))
    return True
""",
            ),
            """
from review import submit
r = dict(votes={},limit=2,done=False)
out = []
assert submit(r,'z',False,out.append) is False
assert submit(r,'a',True,out.append) is False and not out
assert submit(r,'b',True,out.append) is True and out == [('a','b')]
""",
            """
from ballot import record
v = {'u':True}
assert record(v,'u',False)==0 and v == {'u':False}
r = dict(votes={},limit=2,done=False)
for user, yes in [('z',False),('a',True),('a',True)]:
    assert submit(r,user,yes,out.append) is False
def publish(ids):
    assert ids == ('z','a') and r['done']
    assert submit(r,'a',False,out.append) is False
    raise OSError
try:
    submit(r,'z',True,publish)
except OSError:
    assert submit(r,'c',True,out.append) is False
    assert r['votes'] == {'z':True,'a':True} and len(out)==1
else:
    assert False
""",
        ),
        _issue(
            "framing",
            "Preserve split telemetry frames and resume after handler failure.",
            "Do not drop split telemetry frames or replay a failed handler’s frame.",
            "Frames are one unsigned length byte followed by that many payload bytes. "
            "take(buffer) removes and returns one complete payload as bytes from the front of "
            "a bytearray, or returns None without mutation if incomplete. feed extends the same "
            "buffer with incoming bytes then calls handle(payload) for each available frame, "
            "returning the count. Consume before delivery. On handler error propagate and leave "
            "all later bytes buffered for another feed, including an empty feed.",
            (
                "packet",
                """
def take(buffer):
    if not buffer:
        return None
    end = 1 + buffer[0]
    data = bytes(buffer[1:end])
    del buffer[:end]
    return data
""",
                """
def take(buffer):
    if not buffer or len(buffer) <= buffer[0]:
        return None
    end = 1 + buffer[0]
    data = bytes(buffer[1:end])
    del buffer[:end]
    return data
""",
            ),
            (
                "telemetry",
                """
from packet import take

def feed(buffer, incoming, handle):
    buffer.extend(incoming)
    count = 0
    while data := take(buffer):
        handle(data)
        count += 1
    return count
""",
                """
from packet import take

def feed(buffer, incoming, handle):
    buffer.extend(incoming)
    count = 0
    while (data := take(buffer)) is not None:
        handle(data)
        count += 1
    return count
""",
            ),
            """
from telemetry import feed
buf = bytearray()
out = []
assert feed(buf,bytes([2,65]),out.append)==0
assert feed(buf,b'B',out.append)==1 and out == [b'AB']
""",
            """
from packet import take
assert feed(buf,bytes([0]),out.append)==1 and out[-1]==b''
assert not buf
buf.extend([255,1])
assert take(buf) is None and buf==bytes([255,1])
buf.clear()
def reject(data):
    assert type(data) is bytes and data==b'x' and buf==bytes([0,1,9,3])
    raise LookupError
try:
    feed(buf,bytes([1,120,0,1,9,3]),reject)
except LookupError:
    assert feed(buf,b'',out.append)==2 and out[-2:]==[b'',bytes([9])]
    assert buf==bytes([3])
else:
    assert False
""",
        ),
        _issue(
            "outbox",
            "Deliver transaction hooks only after the outermost commit.",
            "Do not deliver transaction hooks on an inner commit or rollback.",
            "stack is a list of hook lists, innermost last. defer(stack, fn) queues fn in the "
            "current transaction, or calls it immediately outside one. commit pops a frame and "
            "appends its hooks to its parent in order, or runs them FIFO when outermost. "
            "transaction pushes a fresh frame, calls work(), then commits and returns the result. "
            "On work error discard just that frame and re-raise. A hook error after commit "
            "propagates, skipping remaining hooks with no further pop. Hooks may defer more work.",
            (
                "hooks",
                """
def defer(stack, fn):
    stack[-1].append(fn)

def commit(stack):
    for fn in stack.pop():
        fn()
""",
                """
def defer(stack, fn):
    if stack:
        stack[-1].append(fn)
    else:
        fn()

def commit(stack):
    batch = stack.pop()
    if stack:
        stack[-1].extend(batch)
    else:
        for fn in batch:
            fn()
""",
            ),
            (
                "transactions",
                """
from hooks import commit

def transaction(stack, work):
    stack.append([])
    try:
        return work()
    finally:
        commit(stack)
""",
                """
from hooks import commit

def transaction(stack, work):
    stack.append([])
    try:
        result = work()
    except BaseException:
        stack.pop()
        raise
    commit(stack)
    return result
""",
            ),
            """
from hooks import defer
from transactions import transaction
s, log = [], []
def queue(n):
    defer(s,lambda:log.append(n))
def abort():
    queue(0)
    raise ValueError
try:
    transaction(s,abort)
except ValueError:
    assert not s and not log
else:
    assert False
""",
            """
queue(1)
assert log == [1]
def outer():
    queue(2)
    transaction(s,lambda:queue(3))
    try:
        transaction(s,abort)
    except ValueError:
        pass
    assert log == [1] and len(s)==1
    defer(s,lambda:queue(4))
    queue(5)
    return 9
assert transaction(s,outer)==9 and log==[1,2,3,4,5] and not s
def broken():
    assert not s
    raise OSError
def schedule():
    defer(s,broken)
    queue(6)
try:
    transaction(s,schedule)
except OSError:
    assert not s and log[-1]==5
else:
    assert False
""",
        ),
    )
