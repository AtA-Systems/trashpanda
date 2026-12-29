"""Original stateful repair lessons. Source strings are data, never run here."""

from textwrap import indent


def _issue(signature, spec, body, correct, bug, *examples):
    entry = "st_" + signature.split("(")[0]
    solution = f"def st_{signature}:\n" + indent(body.strip("\n"), "    ") + "\n"
    if solution.count(correct) != 1:
        raise ValueError(entry)
    starter = solution.replace(correct, bug)
    checks = "".join(f"assert candidate({example}\n" for example in examples)
    return entry, spec, starter, solution, checks


def cases():
    """Return (entry, contract, starter, solution, checks) records."""
    return (
        _issue(
            "erase(text)",
            "Read characters left to right. # deletes the latest surviving character "
            "if any; backslash quotes the next character, including # or backslash. "
            "Drop a dangling backslash. Return the surviving string.",
            r"""
out = ''
quoted = False
for c in text:
    if quoted:
        out += c
        quoted = False
    elif c == '\\':
        quoted = True
    elif c == '#':
        out = out[:-1]
    else:
        out += c
return out
""",
            "out[:-1]", "out[1:]",
            "'ab#') == 'a'",
            "r'#a\\#b') == 'a#b'",
            "'x\\\\') == 'x'",
            "'') == ''",
        ),
        _issue(
            "ledger(commands)",
            "Start at zero. Integers add to the balance. 'save' stacks a snapshot; "
            "'undo' restores and removes the newest snapshot, or does nothing if "
            "none remain. Return the final balance.",
            """
n = 0
stack = []
for x in commands:
    if x == 'save':
        stack.append(n)
    elif x == 'undo':
        if stack:
            n = stack.pop()
    else:
        n += x
return n
""",
            "stack.pop()", "stack.pop(0)",
            "[1,'save',2,'save',4,'undo']) == 3",
            "['undo',-5]) == -5",
            "[]) == 0",
        ),
        _issue(
            "lamps(readings, low, high)",
            "An initially off lamp switches on at readings >= high and off at "
            "readings <= low (low < high). Between thresholds keep its state. "
            "Return a list of zero-based indices where it switches.",
            """
on = False
out = []
for i, x in enumerate(readings):
    if (on and x <= low) or (not on and x >= high):
        on = not on
        out.append(i)
return out
""",
            "x <= low", "x < low",
            "[3,4,2,1],1,3) == [0,3]",
            "[0,2],0,3) == []",
            "[],1,2) == []",
        ),
        _issue(
            "trail(moves)",
            "Start at (0,0). Follow unit moves E (+x), W, N (+y), S. Whenever "
            "you revisit a point on the current path, erase everything after its "
            "earlier occurrence. Return the path as coordinate tuples including origin.",
            """
path = [(0, 0)]
for m in moves:
    x, y = path[-1]
    p = (x + (m == 'E') - (m == 'W'), y + (m == 'N') - (m == 'S'))
    if p in path:
        path = path[:path.index(p)+1]
    else:
        path.append(p)
return path
""",
            "path[:path.index(p)+1]", "path[path.index(p):]",
            "'ENWS') == [(0,0)]",
            "'SNE') == [(0,0),(1,0)]",
            "'') == [(0,0)]",
        ),
        _issue(
            "streak(bits, k)",
            "Return the longest contiguous length in a binary string containing "
            "at most k zeros (k >= 0), or zero if no nonempty segment qualifies.",
            """
left = zeros = best = 0
for i, b in enumerate(bits):
    zeros += b == '0'
    while zeros > k:
        zeros -= bits[left] == '0'
        left += 1
    best = max(best, i - left + 1)
return best
""",
            "zeros > k", "zeros > k + 1",
            "'101101',1) == 4",
            "'000',0) == 0",
            "'',2) == 0",
        ),
        _issue(
            "parcels(weights, limit)",
            "Pack positive integer weights in order into a single open box. "
            "Close it and start another only when the next item would exceed "
            "limit. Each item fits alone. Return the list of filled weights, "
            "including the last nonempty box.",
            """
boxes = []
load = 0
for w in weights:
    if load + w > limit:
        boxes.append(load)
        load = 0
    load += w
if load:
    boxes.append(load)
return boxes
""",
            "w > limit", "w >= limit",
            "[2,3,1],5) == [5,1]",
            "[4],4) == [4]",
            "[],8) == []",
        ),
        _issue(
            "tokens(cap, requests)",
            "Start with cap tokens at time zero. Regain one per tick up to cap. "
            "For each (time, cost) in nondecreasing nonnegative integer time order, "
            "pay the full positive cost if possible, otherwise pay nothing. Return "
            "a list of payment success booleans.",
            """
last = 0
stock = cap
out = []
for t, cost in requests:
    stock = min(cap, stock + t - last)
    last = t
    out.append(stock >= cost)
    if out[-1]:
        stock -= cost
return out
""",
            "min(cap, stock + t - last)", "stock + t - last",
            "3,[(5,4),(5,3),(6,2)]) == [False,True,False]",
            "0,[(1,1)]) == [False]",
            "4,[]) == []",
        ),
        _issue(
            "cache(keys, capacity)",
            "Count misses in an empty least-recently-used cache of nonnegative "
            "capacity. Each string access refreshes recency or inserts on miss, "
            "evicting the oldest access if over capacity.",
            """
recent = []
miss = 0
for key in keys:
    if key in recent:
        recent.remove(key)
    else:
        miss += 1
    recent.append(key)
    if len(recent) > capacity:
        recent.pop(0)
return miss
""",
            "recent.pop(0)", "recent.pop()",
            "'abacba',2) == 5",
            "'aa',0) == 2",
            "'',3) == 0",
        ),
        _issue(
            "seats(n, events)",
            "Number seats from 1 through n. For each (action, name) pair, 'in' "
            "assigns the lowest free seat unless full or already seated; 'out' "
            "frees that person's seat if present. Return final name-to-seat dict.",
            """
used = {}
for action, name in events:
    if action == 'out':
        used.pop(name, None)
    elif name not in used:
        for i in range(1, n + 1):
            if i not in used.values():
                used[name] = i
                break
return used
""",
            "range(1, n + 1)", "range(1, n)",
            "2,[('in','a'),('in','b'),('out','a'),('in','c')]) == {'b':2,'c':1}",
            "0,[('in','a')]) == {}",
            "3,[('out','x'),('in','x'),('in','x')]) == {'x':1}",
        ),
        _issue(
            "bottles(full, rate)",
            "Drink all full bottles, then repeatedly exchange rate empty bottles "
            "for one full bottle and drink it. Return (total drunk, empties left). "
            "Inputs are integers, full >= 0 and rate >= 2.",
            """
drunk = empty = full
while empty >= rate:
    extra, empty = divmod(empty, rate)
    drunk += extra
    empty += extra
return drunk, empty
""",
            "empty += extra", "empty = extra",
            "8,3) == (11,2)",
            "2,3) == (2,2)",
            "0,2) == (0,0)",
        ),
        _issue(
            "dispatch(workers, jobs)",
            "For positive workers initially idle from time 0, assign each "
            "(release, duration) job in given order to the worker who can start "
            "it earliest, breaking ties by lowest zero-based id. Append to that "
            "worker's queue. Return (id, start) pairs in job order.",
            """
free = [0] * workers
out = []
for release, duration in jobs:
    start, i = min((max(t, release), i) for i, t in enumerate(free))
    free[i] = start + duration
    out.append((i, start))
return out
""",
            "start + duration", "duration",
            "1,[(4,2),(5,1)]) == [(0,4),(0,6)]",
            "2,[(0,2),(0,3),(4,1)]) == [(0,0),(1,0),(0,4)]",
            "2,[]) == []",
        ),
        _issue(
            "rotation(bursts, quantum)",
            "Jobs with positive integer bursts start queued in index order. "
            "Run the front job for up to quantum positive ticks, returning it "
            "to the rear if unfinished. Return completion times by original "
            "index, starting the clock at zero. Leave bursts unchanged.",
            """
queue = list(enumerate(bursts))
done = [0] * len(queue)
t = 0
while queue:
    i, n = queue.pop(0)
    t += min(n, quantum)
    if n > quantum:
        queue.append((i, n - quantum))
    else:
        done[i] = t
return done
""",
            "min(n, quantum)", "quantum",
            "[5,1,2],2) == [8,3,5]",
            "[1],3) == [1]",
            "[],1) == []",
        ),
        _issue(
            "cooldown(tasks, gap)",
            "Run the given string of unit tasks in order from time zero. "
            "Between successive copies of a letter require at least gap intervening "
            "slots (gap >= 0). Idle only when necessary. Return elapsed slots.",
            """
ready = {}
t = 0
for key in tasks:
    t = max(t, ready.get(key, 0)) + 1
    ready[key] = t + gap
return t
""",
            "t + gap", "t + gap + 1",
            "'aba',2) == 4",
            "'aaa',0) == 3",
            "'',2) == 0",
        ),
        _issue(
            "windows(busy, end)",
            "Return maximal positive-length free intervals as sorted tuples in "
            "[0,end), given unordered, possibly overlapping half-open busy "
            "intervals (a,b) with 0 <= a < b <= end.",
            """
pos = 0
free = []
for a, b in sorted(busy):
    if pos < a:
        free.append((pos, a))
    pos = max(pos, b)
if pos < end:
    free.append((pos, end))
return free
""",
            "max(pos, b)", "b",
            "[(3,4),(1,7)],9) == [(0,1),(7,9)]",
            "[(0,1),(1,3)],3) == []",
            "[],5) == [(0,5)]",
        ),
        _issue(
            "rooms(bookings)",
            "Return the minimum number of rooms for all unordered bookings "
            "(start,end) with start < end. A room can be reused at the exact "
            "end time. Each booking needs one room.",
            """
events = []
for a, b in bookings:
    events.extend([(a, 1), (b, -1)])
peak = active = 0
for t, change in sorted(events):
    active += change
    peak = max(peak, active)
return peak
""",
            "sorted(events)", "sorted(events, key=lambda e: e[0])",
            "[(2,4),(0,2)]) == 1",
            "[(0,5),(1,3),(2,6)]) == 3",
            "[]) == 0",
        ),
        _issue(
            "waves(needs)",
            "Given a dict of task names to lists of prerequisite names (all "
            "keys), return a list of rounds. Each round runs all remaining tasks "
            "whose prerequisites finished in earlier rounds, sorted by name. "
            "Return None if stuck.",
            """
done = set()
out = []
while len(done) < len(needs):
    batch = sorted(k for k in needs if k not in done and set(needs[k]) <= done)
    if not batch:
        return None
    done.update(batch)
    out.append(batch)
return out
""",
            "return None", "return out",
            "{'x':['x']}) is None",
            "{'z':[],'b':['z'],'a':[]}) == [['a','z'],['b']]",
            "{}) == []",
        ),
        _issue(
            "trips(arrivals, departures, seats)",
            "Passengers arrive at sorted times and wait FIFO. Each sorted "
            "departure takes up to seats waiting passengers, including arrivals "
            "at that time. Return a list of their boarding times in arrival "
            "order with None for those left behind.",
            """
out = []
i = 0
for t in departures:
    for _ in range(seats):
        if i == len(arrivals) or arrivals[i] > t:
            break
        out.append(t)
        i += 1
return out + [None] * (len(arrivals) - i)
""",
            "arrivals[i] > t", "arrivals[i] >= t",
            "[1,2,2,6],[2,5],2) == [2,2,5,None]",
            "[0],[],3) == [None]",
            "[],[0],1) == []",
        ),
        _issue(
            "meetings(slots)",
            "Return the maximum count of nonoverlapping meetings selectable "
            "from unordered half-open intervals (start,end) of positive length. "
            "Touching endpoints are allowed.",
            """
last = float('-inf')
n = 0
for a, b in sorted(slots, key=lambda p: p[1]):
    if a >= last:
        n += 1
        last = b
return n
""",
            "p[1]", "p[0]",
            "[(0,9),(1,2),(2,3)]) == 2",
            "[(-4,-1),(-2,0)]) == 1",
            "[]) == 0",
        ),
        _issue(
            "pings(periods, count)",
            "Positive integer periods define alarms indexed from zero, first "
            "ringing at their period then every period. Return the first count "
            "(time,index) rings sorted by time then index. No alarms means [].",
            """
import heapq
q = [(p, i) for i, p in enumerate(periods)]
heapq.heapify(q)
out = []
while q and len(out) < count:
    t, i = heapq.heappop(q)
    out.append((t, i))
    heapq.heappush(q, (t + periods[i], i))
return out
""",
            "t + periods[i]", "2 * t",
            "[2],3) == [(2,0),(4,0),(6,0)]",
            "[4,2],3) == [(2,1),(4,0),(4,1)]",
            "[],4) == []",
            "[1],0) == []",
        ),
        _issue(
            "calendar(days, closures, length)",
            "Find the earliest start day for length consecutive open days in "
            "days numbered 1 through days. closures lists closed day numbers. "
            "Return None if impossible. length is positive.",
            """
run = 0
for day in range(1, days + 1):
    run = 0 if day in closures else run + 1
    if run == length:
        return day - length + 1
return None
""",
            "0 if day", "run if day",
            "6,[2,3],3) == 4",
            "3,[2],3) is None",
            "1,[],1) == 1",
        ),
        _issue(
            "sessions(times, gap)",
            "Group sorted timestamps into sessions, starting a new one only "
            "when the gap from the previous event exceeds gap. Return ordered "
            "(first, last, count) tuples, counting duplicate events.",
            """
out = []
for t in times:
    if not out or t - out[-1][1] > gap:
        out.append((t, t, 1))
    else:
        start, _, n = out[-1]
        out[-1] = (start, t, n + 1)
return out
""",
            "out[-1][1]", "out[-1][0]",
            "[1,3,5,8],2) == [(1,5,3),(8,8,1)]",
            "[2,2],0) == [(2,2,2)]",
            "[],5) == []",
        ),
        _issue(
            "presence(events, end)",
            "Sum logged-in duration per user from chronological (time,user,action) "
            "events no later than end. Start offline, ignore redundant 'in' or "
            "'out', close open spans at end. Return a dict including every user "
            "seen even if duration is zero.",
            """
active = {}
total = {}
for t, u, a in events:
    total.setdefault(u, 0)
    if a == 'in':
        active.setdefault(u, t)
    elif u in active:
        total[u] += t - active.pop(u)
for u, t in active.items():
    total[u] += end - t
return total
""",
            "active.setdefault(u, t)", "active[u] = t",
            "[(1,'a','in'),(3,'a','in'),(4,'a','out')],6) == {'a':3}",
            "[(0,'b','out'),(2,'a','in')],5) == {'a':3,'b':0}",
            "[],1) == {}",
        ),
        _issue(
            "browser(home, actions)",
            "Start at home. '<' and '>' move back and forward one page if "
            "possible. Any other string visits a new page, discarding forward "
            "history. Return the current page after every action as a list.",
            """
pages = [home]
i = 0
out = []
for a in actions:
    if a == '<':
        i = max(0, i - 1)
    elif a == '>':
        i = min(len(pages)-1, i + 1)
    else:
        pages[i+1:] = [a]
        i += 1
    out.append(pages[i])
return out
""",
            "pages[i+1:] = [a]", "pages.append(a)",
            "'h',['a','<','b','>']) == ['a','h','b','b']",
            "'h',['<','x','<','>']) == ['h','x','h','x']",
            "'h',[]) == []",
        ),
        _issue(
            "versions(writes, queries)",
            "Writes are unordered (time,value) pairs with integer times and "
            "string values. For each query time return the latest value written "
            "at or before it, or None, as a list in query order. Later input "
            "wins ties.",
            """
history = dict(writes)
out = []
for q in queries:
    t = max((t for t in history if t <= q), default=None)
    out.append(history.get(t))
return out
""",
            "dict(writes)", "dict(reversed(writes))",
            "[(4,'c'),(2,'b'),(2,'a')],[3,1,4]) == ['a',None,'c']",
            "[],[0]) == [None]",
            "[(1,'x')],[]) == []",
        ),
        _issue(
            "exclusive(events)",
            "For a balanced nested chronological trace of (time, function name, "
            "'call' or 'return'), sum elapsed time spent at the top of the stack "
            "per name, including recursive invocations. Return a dict including "
            "zero-duration calls. Timestamps are interval boundaries.",
            """
stack = []
total = {}
last = 0
for t, name, action in events:
    if stack:
        total[stack[-1]] += t - last
    if action == 'call':
        stack.append(name)
        total.setdefault(name, 0)
    else:
        stack.pop()
    last = t
return total
""",
            "stack[-1]", "stack[0]",
            "[(1,'a','call'),(2,'b','call'),(4,'b','return'),(5,'a','return')]) == {'a':2,'b':2}",
            "[(2,'a','call'),(2,'a','return')]) == {'a':0}",
            "[]) == {}",
        ),
        _issue(
            "notices(events, quiet)",
            "Read chronological (time,message) events. Emit each unless less "
            "than quiet time has elapsed since the last emission of that message. "
            "Return emitted pairs in order. Suppressed events do not reset timers.",
            """
last = {}
out = []
for t, msg in events:
    if msg not in last or t - last[msg] >= quiet:
        out.append((t, msg))
        last[msg] = t
return out
""",
            "        last[msg] = t", "    last[msg] = t",
            "[(1,'x'),(3,'x'),(4,'x')],3) == [(1,'x'),(4,'x')]",
            "[(1,'a'),(1,'b')],2) == [(1,'a'),(1,'b')]",
            "[],0) == []",
        ),
        _issue(
            "revisions(events)",
            "Apply (key, value) edits to an empty mapping. None deletes. "
            "Return a dict mapping every mentioned key to its number of actual "
            "state changes, ignoring repeated values and absent deletions.",
            """
data = {}
counts = {}
for k, v in events:
    counts.setdefault(k, 0)
    if data.get(k) != v:
        counts[k] += 1
        if v is None:
            del data[k]
        else:
            data[k] = v
return counts
""",
            "data.get(k) != v", "v is not None or k in data",
            "[('a',1),('a',1),('a',None)]) == {'a':2}",
            "[('b',None)]) == {'b':0}",
            "[]) == {}",
        ),
        _issue(
            "matches(events)",
            "For each ('send', id) enqueue its zero-based event index under "
            "that id. Each ('ack', id) consumes the earliest unmatched send "
            "for the same id if present. Return (send index, ack index) pairs "
            "in ack order. IDs are strings.",
            """
pending = {}
out = []
for i, (action, key) in enumerate(events):
    q = pending.setdefault(key, [])
    if action == 'send':
        q.append(i)
    elif q:
        out.append((q.pop(0), i))
return out
""",
            "q.pop(0)", "q.pop()",
            "[('send','a'),('send','a'),('ack','a')]) == [(0,2)]",
            "[('ack','a'),('send','b'),('ack','a'),('ack','b')]) == [(1,3)]",
            "[]) == []",
        ),
        _issue(
            "drawdown(values)",
            "For a list of daily prices, return (largest drop, peak index, "
            "trough index) from an earlier to a later day, indices zero-based. "
            "Prefer earliest trough then earliest peak. If no positive drop "
            "return (0,None,None).",
            """
best = (0, None, None)
p = 0
for i, x in enumerate(values):
    if x > values[p]:
        p = i
    drop = values[p] - x
    if drop > best[0]:
        best = (drop, p, i)
return best
""",
            "drop > best", "drop >= best",
            "[4,4,1,5,2]) == (3,0,2)",
            "[1,2]) == (0,None,None)",
            "[]) == (0,None,None)",
        ),
        _issue(
            "meter(readings, modulus)",
            "Read a cyclic counter with readings from 0 through modulus-1. "
            "Between samples it advances by fewer than modulus ticks. Return "
            "the total ticks between first and last samples, zero for fewer than two.",
            """
total = 0
for a, b in zip(readings, readings[1:]):
    total += (b - a) % modulus
return total
""",
            "(b - a) % modulus", "abs(b - a)",
            "[9,1,1,0],10) == 11",
            "[3],5) == 0",
            "[],8) == 0",
        ),
        _issue(
            "areas(changes, end)",
            "A signal starts at zero at time zero. Each chronological (time, "
            "level) sets its value until the next change, last update winning "
            "ties. Return its signed area through end. Times lie in [0,end].",
            """
area = level = prev = 0
for t, x in changes:
    area += level * (t - prev)
    prev, level = t, x
return area + level * (end - prev)
""",
            "level * (t - prev)", "x * (t - prev)",
            "[(2,3),(4,-1)],7) == 3",
            "[(0,5),(0,2)],3) == 6",
            "[],5) == 0",
        ),
        _issue(
            "target_sums(numbers, target)",
            "Count nonempty contiguous slices of an integer list summing to "
            "target, counting overlapping slices at different positions separately.",
            """
seen = {0: 1}
s = count = 0
for x in numbers:
    s += x
    count += seen.get(s - target, 0)
    seen[s] = seen.get(s, 0) + 1
return count
""",
            "seen.get(s, 0) + 1", "1",
            "[0,0,0],0) == 6",
            "[1,-1,1],1) == 3",
            "[],0) == 0",
        ),
        _issue(
            "leaders(votes)",
            "After each vote for a string name, report the current leader in "
            "a list. Highest cumulative count wins; ties favor whoever reached "
            "that count first.",
            """
counts = {}
out = []
high = 0
for name in votes:
    counts[name] = counts.get(name, 0) + 1
    if counts[name] > high:
        high = counts[name]
        leader = name
    out.append(leader)
return out
""",
            "] > high", "] >= high",
            "'abba') == ['a','a','b','b']",
            "['z']) == ['z']",
            "[]) == []",
        ),
        _issue(
            "bands(values, width)",
            "Group integer values into half-open bands [k*width,(k+1)*width) "
            "for positive integer width and integer k. Return a dict from "
            "occupied band lower bounds to (count,sum) tuples.",
            """
out = {}
for x in values:
    key = x // width * width
    n, s = out.get(key, (0, 0))
    out[key] = (n + 1, s + x)
return out
""",
            "x // width", "int(x / width)",
            "[-1,-3,0,3],3) == {-3:(2,-4),0:(1,0),3:(1,3)}",
            "[2,2],1) == {2:(2,4)}",
            "[],4) == {}",
        ),
        _issue(
            "runs(items)",
            "Run-length encode a list of strings into (string,count) tuples "
            "in order. None entries separate runs but are not encoded themselves.",
            """
out = []
prev = None
for x in items:
    if x is not None:
        if prev == x:
            out[-1] = (x, out[-1][1] + 1)
        else:
            out.append((x, 1))
    prev = x
return out
""",
            "    prev = x", "        prev = x",
            "['a','a',None,'a']) == [('a',2),('a',1)]",
            "[None,'','',None]) == [('',2)]",
            "[]) == []",
        ),
        _issue(
            "weighted(rows)",
            "For (group, integer score, nonnegative integer weight) rows, "
            "return a dict of group to weighted mean (sum of score times weight "
            "divided by total weight), or None for zero total weight.",
            """
acc = {}
for k, x, w in rows:
    s, n = acc.get(k, (0, 0))
    acc[k] = (s + x*w, n + w)
return {k: s/n if n else None for k, (s, n) in acc.items()}
""",
            "n + w", "n + 1",
            "[('a',2,1),('a',6,3)]) == {'a':5.0}",
            "[('z',4,0)]) == {'z':None}",
            "[]) == {}",
        ),
        _issue(
            "distinct(keys, width)",
            "For every full contiguous window of positive integer width in "
            "a list of strings, return its number of distinct strings in a "
            "list from left to right. No full windows means [].",
            """
freq = {}
out = []
for i, k in enumerate(keys):
    freq[k] = freq.get(k, 0) + 1
    if i >= width:
        old = keys[i-width]
        freq[old] -= 1
        if not freq[old]:
            del freq[old]
    if i + 1 >= width:
        out.append(len(freq))
return out
""",
            "del freq[old]", "freq[old] = 0",
            "'abbc',2) == [2,1,2]",
            "'aaa',1) == [1,1,1]",
            "'ab',3) == []",
        ),
        _issue(
            "settle(transfers)",
            "Given (sender, recipient, positive amount) transfers between named "
            "accounts initially at zero, return a dict of final nonzero balances "
            "(received minus sent). Allow overdrafts and self-transfers.",
            """
balances = {}
for a, b, x in transfers:
    balances[a] = balances.get(a, 0) - x
    balances[b] = balances.get(b, 0) + x
return {k: v for k, v in balances.items() if v}
""",
            "balances.get(b, 0) + x", "x",
            "[('a','b',4),('b','a',1)]) == {'a':-3,'b':3}",
            "[('a','a',3)]) == {}",
            "[]) == {}",
        ),
        _issue(
            "rain(heights)",
            "Return the total water trapped between unit-width bars of given "
            "nonnegative integer heights after rain. Water escapes over either "
            "outer edge; each bar holds water up to the lower of the highest "
            "bars on its left and right.",
            """
right = []
high = 0
for h in reversed(heights):
    high = max(high, h)
    right.append(high)
left = total = 0
for h in heights:
    left = max(left, h)
    total += min(left, right.pop()) - h
return total
""",
            "min(left, right.pop())", "max(left, right.pop())",
            "[3,0,1,2]) == 3",
            "[1,2,3]) == 0",
            "[]) == 0",
        ),
        _issue(
            "groups(pairs)",
            "Each pair of names links two people, possibly the same person. "
            "After each link return the number of connected groups among names "
            "seen so far as a list. Links are undirected and transitive.",
            """
groups = []
out = []
for a, b in pairs:
    merged = {a, b}
    keep = []
    for g in groups:
        if g & merged:
            merged.update(g)
        else:
            keep.append(g)
    groups = keep + [merged]
    out.append(len(groups))
return out
""",
            "g & merged", "a in g",
            "[('a','b'),('c','d'),('b','c')]) == [1,2,1]",
            "[('x','x'),('x','x')]) == [1,1]",
            "[]) == []",
        ),
    )
