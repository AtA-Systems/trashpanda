"""Original maintenance pairs, in fixed order. Only cases()[:32] are training data.

Both styles of cases()[32:] are reserved for calibration. Guest code is data;
use ms8_repair.verdict for execution, never the host interpreter.
"""

from textwrap import indent

from .ms8_cases import Case


def answer(case: Case) -> str:
    return "\n".join(f"```python\n{case.solution[name]}```" for name in case.files)


def _issue(key, plain, negative, contract, helper, caller, public, hidden):
    """Share signatures, imports and contract across broken/fixed and both leads."""
    dep, sig, bad, good = helper
    app, main, old, new = caller
    use = f"from {dep} import {sig.split('(')[0]}\n"
    imports = use + f"from {app} import {main.split('(')[0]}\n"

    def module(signature, body):
        return f"def {signature}:\n{indent(body, '    ')}\n"

    return Case(
        key,
        f"{plain}. {contract}",
        f"{negative}. {contract}",
        {dep: module(sig, bad), app: use + module(main, old)},
        imports + public + "\n",
        hidden + "\n",
        {dep: module(sig, good), app: use + module(main, new)},
    )


def cases() -> tuple[Case, ...]:
    return (
        _issue(
            "studio-tally",
            "Count live microphones by channel",
            "Never count a channel still muted at airtime",
            "apply mutates a set: +name goes live, -name mutes even if already silent. "
            "count starts silent and returns the final live count.",
            (
                "console",
                "apply(live, event)",
                "live.add(event)",
                "name = event[1:]\nif event.startswith('+'):\n    live.add(name)\nelse:\n    live.discard(name)",
            ),
            (
                "studio",
                "count(events)",
                "live = set()\nfor event in set(events):\n    apply(live,event)\nreturn len(live)",
                "live = set()\nfor event in events:\n    apply(live, event)\nreturn len(live)",
            ),
            "assert count(['+A','+B','-A']) == 1",
            "s = set()\napply(s, '-x')\napply(s, '+xy')\nassert s == {'xy'}\nassert count(['+a','+a','-b']) == 1 and count([]) == 0",
        ),
        _issue(
            "printer-spool",
            "Keep each booklet on separate sheets",
            "Do not print the next booklet on a previous booklet's reverse",
            "pad returns a fresh page list with None appended for odd length. "
            "spool concatenates padded booklets in order.",
            (
                "duplex",
                "pad(pages)",
                "return pages",
                "return pages + [None] * (len(pages) % 2)",
            ),
            (
                "press",
                "spool(books)",
                "return pad(sum(books, []))",
                "return [p for book in books for p in pad(book)]",
            ),
            "assert spool([[1],[2]]) == [1,None,2,None]",
            "p = [0,1]\nassert pad(p) == p and pad(p) is not p\nassert spool([[],p,[3]]) == [0,1,3,None]\nassert p == [0,1]",
        ),
        _issue(
            "audit-mask",
            "Redact sensitive audit fields",
            "Never expose a secret through mixed case or nested audit fields",
            "private matches pin and token exactly ignoring case. scrub rebuilds nested "
            "dicts replacing entire values under private keys with '*'; other leaves are strings.",
            (
                "privacy",
                "private(key)",
                "return key == 'pin'",
                "return key.lower() in ('pin', 'token')",
            ),
            (
                "auditlog",
                "scrub(row)",
                "return {k: v for k,v in row.items() if not private(k)}",
                "if isinstance(row, str):\n    return row\nreturn {k: '*' if private(k) else scrub(v) for k,v in row.items()}",
            ),
            "assert scrub({'a':{'PIN':'9'}}) == {'a':{'PIN':'*'}}",
            "r = {'Token':{},'pins':'x'}\nassert private('ToKen') and not private('pins')\nassert scrub(r) == {'Token':'*','pins':'x'} and r['Token'] == {}",
        ),
        _issue(
            "shift-bell",
            "Roll daily alarms forward from the current minute",
            "Do not defer an alarm due now or skip one across midnight",
            "wait returns minutes until a daily bell (inputs 0..1439). next_bell returns "
            "the soonest bell's clock minute or None for an empty schedule.",
            (
                "dial",
                "wait(now, bell)",
                "return abs(bell-now)",
                "return (bell-now) % 1440",
            ),
            (
                "roster",
                "next_bell(now, bells)",
                "return min(bells, key=lambda b: wait(b,now))",
                "return min(bells, key=lambda b: wait(now, b), default=None)",
            ),
            "assert next_bell(100,[90,110]) == 110",
            "assert wait(1439,0) == 1 and wait(5,5) == 0\nassert next_bell(800,[30,4]) == 4 and next_bell(0,[]) is None",
        ),
        _issue(
            "meter-wrap",
            "Accumulate counter travel across rollovers",
            "Never bill a device replacement as a counter rollover",
            "step gives forward distance on a 10000-tick dial (equal means zero). "
            "usage sums consecutive steps; None breaks continuity.",
            ("dialmeter", "step(a, b)", "return b-a", "return (b-a) % 10000"),
            (
                "utility",
                "usage(readings)",
                "return step(readings[0], readings[-1])",
                "return sum(step(a,b) for a,b in zip(readings,readings[1:]) if None not in (a,b))",
            ),
            "assert usage([9999,2,None,20,21]) == 4",
            "assert step(9998,0) == 2 and step(6,6) == 0\nassert usage([9,1,9,1]) == 19992\nassert usage([]) == usage([None,0,None]) == 0",
        ),
        _issue(
            "banner-slots",
            "Expand named banner slots simultaneously",
            "Do not expand placeholders introduced by a replacement",
            "slot returns the mapped string or original {name} for unknown names. "
            "render replaces each {lowercase ASCII letters} token once, leaving other text intact.",
            (
                "bindings",
                "slot(name, values)",
                "return values.get(name, '')",
                "return values.get(name, '{' + name + '}')",
            ),
            (
                "banner",
                "render(text, values)",
                "for k in values:\n    text = text.replace('{'+k+'}', slot(k,values))\nreturn text",
                "import re\nreturn re.sub(r'{([a-z]+)}', lambda m: slot(m[1], values), text)",
            ),
            "assert render('{a}/{b}',{'a':'{b}','b':'x'}) == '{b}/x'",
            "assert slot('z',{}) == '{z}'\nassert render('{ab}{ab}{X}{c}',{'ab':'','X':'1'}) == '{X}{c}'",
        ),
        _issue(
            "rack-fit",
            "Place crates into the first rack with room",
            "Never split a crate or reuse space already filled",
            "place subtracts positive size from the first sufficient capacity in place, "
            "returning index or None on failure. load returns one result per crate in arrival order.",
            (
                "shelf",
                "place(room, size)",
                "return room.index(max(room))",
                "for i, free in enumerate(room):\n    if free >= size:\n        room[i] -= size\n        return i",
            ),
            (
                "warehouse",
                "load(room, crates)",
                "return [place(room[:], c) for c in sorted(crates)]",
                "return [place(room, c) for c in crates]",
            ),
            "assert load([3,5],[3,4,2]) == [0,1,None]",
            "r = [2,8]\nassert place(r,3) == 1 and r == [2,5]\nassert load(r,[9,2,5]) == [None,0,1] and r == [0,0]\nassert place([],1) is None",
        ),
        _issue(
            "feed-preview",
            "Limit previews by published post count",
            "Do not consume feed items beyond the requested published posts",
            "published reads a dict's optional live flag (default False). preview returns "
            "the first n live dicts from an iterator or fewer at exhaustion; n >= 0.",
            ("post", "published(row)", "return True", "return row.get('live', False)"),
            (
                "newsfeed",
                "preview(rows, n)",
                "return list(filter(published,list(rows)[:n]))",
                "from itertools import islice\nreturn list(islice(filter(published, rows), n))",
            ),
            "assert preview(iter([{}, {'live':True}]),1) == [{'live':True}]",
            "rows = iter([{'live':True},{}])\nassert not published({}) and published({'live':True})\nassert preview(rows,0) == [] and len(preview(rows,1)) == 1\nassert next(rows) == {} and preview(rows,2) == []",
        ),
        _issue(
            "ledger-cents",
            "Round invoice entries independently",
            "Do not let fractional cents cancel before rounding",
            "cents converts a decimal dollar string to integer cents, nearest with ties away "
            "from zero. balance returns the signed sum in cents.",
            (
                "cash",
                "cents(value)",
                "return int(float(value)*100)",
                "from decimal import Decimal, ROUND_HALF_UP\nreturn int((Decimal(value)*100).to_integral_value(rounding=ROUND_HALF_UP))",
            ),
            (
                "invoice",
                "balance(entries)",
                "return cents(str(sum(map(float,entries))))",
                "return sum(map(cents, entries))",
            ),
            "assert balance(['0.005','0.005']) == 2",
            "assert cents('-1.005') == -101 and cents('0.0049') == 0\nassert balance(['2','-0.015']) == 198 and balance([]) == 0",
        ),
        _issue(
            "patchbay",
            "Maintain exclusive cable connections",
            "Never leave a socket assigned to two plugs",
            "connect mutates plug->socket, evicting any other occupant and moving that plug. "
            "wire builds a fresh socket->plug map from ordered (plug,socket) events.",
            (
                "cables",
                "connect(links, plug, socket)",
                "links[plug] = socket",
                "for p in list(links):\n    if links[p] == socket:\n        del links[p]\nlinks[plug] = socket",
            ),
            (
                "stage",
                "wire(events)",
                "links = {}\nfor p,s in events:\n    connect(links,p,s)\nreturn links",
                "links = {}\nfor p,s in events:\n    connect(links,p,s)\nreturn {s:p for p,s in links.items()}",
            ),
            "assert wire([('a',1),('b',1),('b',2)]) == {2:'b'}",
            "d = {'x':0,'y':2}\nconnect(d,'y',0)\nassert d == {'y':0}\nassert wire([('x',0),('x',0),('z',2)]) == {0:'x',2:'z'}",
        ),
        _issue(
            "quiz-key",
            "Score multi-select questions with partial credit",
            "Do not reward duplicate selections or carry negative points to another question",
            "points scores distinct picks +1 per right and -1 per wrong, floor zero. "
            "grade sums questions from a key dict; answers dict may omit IDs or include extras.",
            (
                "rubric",
                "points(right, picks)",
                "return sum(p in right for p in picks)",
                "chosen = set(picks)\nreturn max(0, len(chosen.intersection(right)) - len(chosen.difference(right)))",
            ),
            (
                "exam",
                "grade(key, answers)",
                "return sum(points(key[k],v) for k,v in answers.items())",
                "return sum(points(v,answers.get(k,[])) for k,v in key.items())",
            ),
            "assert grade({1:'ab'},{1:'aax'}) == 0",
            "assert points('abc','aab') == 2 and points('','xx') == 0\nassert grade({1:'a',2:'b',3:'c'},{1:'x',2:'b',4:'d'}) == 1",
        ),
        _issue(
            "sensor-latch",
            "Stabilize alarm transitions with hysteresis",
            "Do not clear an active alarm inside the dead band",
            "state turns on at >=80, off at <=60, else retains prior bool. "
            "edges starts off and returns zero-based indices of changes in either direction.",
            (
                "thermostat",
                "state(on, temp)",
                "return temp > 80",
                "return temp >= 80 or (on and temp > 60)",
            ),
            (
                "monitor",
                "edges(temps)",
                "return [i for i,t in enumerate(temps) if state(False,t)]",
                "on = False\nout = []\nfor i,t in enumerate(temps):\n    if state(on,t) != on:\n        on = not on\n        out.append(i)\nreturn out",
            ),
            "assert edges([80,70,81,60]) == [0,3]",
            "assert state(True,61) and not state(False,79)\nassert edges([60,90,90,59,80]) == [1,3,4] and edges([]) == []",
        ),
        _issue(
            "mail-thread",
            "Group replies by cleaned subject",
            "Do not split threads on repeated reply markers or subject case",
            "topic strips whitespace, casefolds, then repeatedly removes leading re: and "
            "following spaces. threads maps each topic to message IDs in (id,subject) input order.",
            (
                "subject",
                "topic(text)",
                "return text.replace('Re:', '')",
                "text = text.strip().casefold()\nwhile text.startswith('re:'):\n    text = text[3:].lstrip()\nreturn text",
            ),
            (
                "mailboxview",
                "threads(messages)",
                "return {topic(s):i for i,s in messages}",
                "out = {}\nfor i,s in messages:\n    out.setdefault(topic(s), []).append(i)\nreturn out",
            ),
            "assert threads([(4,'Re: hi'),(1,'HI')]) == {'hi':[4,1]}",
            "assert topic(' RE:re: Straße ') == 'strasse'\nassert threads([(0,'a re:b'),(2,'Re:')]) == {'a re:b':[0],'':[2]}",
        ),
        _issue(
            "label-lanes",
            "Disambiguate exported column names",
            "Never issue a duplicate label even when a suffix is already in use",
            "unique returns name if free else adds _2, _3 etc taking the first free suffix. "
            "headers processes names left to right reserving each emitted label.",
            (
                "labels",
                "unique(name, used)",
                "return name if name not in used else name+'_2'",
                "candidate = name\ni = 2\nwhile candidate in used:\n    candidate = f'{name}_{i}'\n    i += 1\nreturn candidate",
            ),
            (
                "exporter",
                "headers(names)",
                "return [unique(n,set()) for n in names]",
                "out = []\nfor n in names:\n    out.append(unique(n,out))\nreturn out",
            ),
            "assert headers(['x','x_2','x']) == ['x','x_2','x_3']",
            "assert unique('a',{'a','a_3'}) == 'a_2'\nassert headers(['x','x','x_2','X']) == ['x','x_2','x_2_2','X']",
        ),
        _issue(
            "radio-frame",
            "Respect byte lengths in radio packets",
            "Do not count Unicode characters as bytes or separate frames with delimiters",
            "frame prefixes UTF-8 bytes with their length in one unsigned byte (payload <=255 bytes). "
            "packet returns concatenated frames as bytes.",
            (
                "framing",
                "frame(text)",
                "return bytes([len(text)]) + text.encode()",
                "data = text.encode()\nreturn bytes([len(data)]) + data",
            ),
            (
                "radio",
                "packet(texts)",
                "return b'|'.join(map(frame,texts))",
                "return b''.join(map(frame,texts))",
            ),
            "assert packet(['é','']) == bytes([2,195,169,0])",
            "assert frame('a'*255) == bytes([255])+b'a'*255\nassert packet([]) == b'' and packet(['|']) == bytes([1,124])",
        ),
        _issue(
            "policy-bits",
            "Apply individual device features to a bit register",
            "Never toggle an already satisfied flag or overwrite unrelated bits",
            "set_bit returns the integer with bit i (least significant is zero) set to bool value. "
            "configure applies ordered (index,value) edits to the starting integer.",
            (
                "register",
                "set_bit(word, i, value)",
                "return word ^ (1 << i)",
                "mask = 1 << i\nreturn word | mask if value else word & ~mask",
            ),
            (
                "device",
                "configure(word, edits)",
                "for i,v in edits:\n    word = set_bit(0,i,v)\nreturn word",
                "for i,v in edits:\n    word = set_bit(word,i,v)\nreturn word",
            ),
            "assert configure(5,[(0,False),(3,True)]) == 12",
            "assert set_bit(7,1,True) == 7 and set_bit(8,1,False) == 8\nassert configure(2,[(4,True),(4,False)]) == 2 and configure(9,[]) == 9",
        ),
        _issue(
            "booth-calendar",
            "Schedule follow-ups on working days",
            "Do not count weekends or closure dates toward follow-up delays",
            "open_day accepts weekday dates outside closed (a set of dates). due advances "
            "a datetime.date by n working days excluding start; zero returns start unchanged.",
            (
                "opening",
                "open_day(day, closed)",
                "return day.weekday() < 5",
                "return day.weekday() < 5 and day not in closed",
            ),
            (
                "clinic",
                "due(start, n, closed)",
                "from datetime import timedelta\nday = start + timedelta(days=n)\nwhile not open_day(day,closed):\n    day += timedelta(days=1)\nreturn day",
                "from datetime import timedelta\nwhile n:\n    start += timedelta(days=1)\n    n -= open_day(start, closed)\nreturn start",
            ),
            "from datetime import date\nd = date(2024,3,1)\nassert due(d,1,{date(2024,3,4)}) == date(2024,3,5)",
            "assert not open_day(d,{d}) and open_day(d,set())\nassert due(d,0,{d}) == d and due(d,2,set()) == date(2024,3,5)",
        ),
        _issue(
            "stencil-blend",
            "Composite transparent sprites in paint order",
            "Never erase a painted pixel with a transparent one",
            "over takes two equal width strings, using top except where it is '.'. "
            "paint starts with width dots and overlays rows from first to last.",
            (
                "pixels",
                "over(base, top)",
                "return top",
                "return ''.join(a if b == '.' else b for a,b in zip(base,top))",
            ),
            (
                "sprite",
                "paint(width, rows)",
                "base = '.' * width\nfor row in reversed(rows):\n    base = over(base,row)\nreturn base",
                "base = '.' * width\nfor row in rows:\n    base = over(base,row)\nreturn base",
            ),
            "assert paint(3,['ab.','.cd']) == 'acd'",
            "assert over('x.y','.. ') == 'x. '\nassert paint(2,[]) == '..' and paint(1,['a','b','.']) == 'b'",
        ),
        _issue(
            "batch-trace",
            "Preserve row numbers in import diagnostics",
            "Do not stop at the first invalid quantity or renumber rejected rows",
            "quantity accepts only positive ASCII decimal digit strings, returning int or None. "
            "inspect_rows returns (sum of valid amounts, list of one-based invalid positions).",
            (
                "quantityfield",
                "quantity(text)",
                "return int(text)",
                "if text.isascii() and text.isdecimal():\n    return int(text) or None",
            ),
            (
                "intake",
                "inspect_rows(rows)",
                "return sum(map(quantity,rows)), []",
                "total = 0\nbad = []\nfor i,s in enumerate(rows,1):\n    n = quantity(s)\n    if n is None:\n        bad.append(i)\n    else:\n        total += n\nreturn total,bad",
            ),
            "assert inspect_rows(['2','0','-1','03']) == (5,[2,3])",
            "assert quantity('00') is None and quantity('08') == 8\nassert inspect_rows(['','١',' 4','+3','x','9']) == (9,[1,2,3,4,5])",
        ),
        _issue(
            "poster-ratio",
            "Scale previews within both display limits",
            "Never enlarge a small image or distort its aspect ratio by clipping axes separately",
            "scale returns the largest common factor <=1 fitting (w,h) within (x,y), "
            "all positive. preview returns scaled dimensions rounded down, minimum one per axis.",
            (
                "sizing",
                "scale(w, h, x, y)",
                "return x/w",
                "from fractions import Fraction\nreturn min(1, Fraction(x,w), Fraction(y,h))",
            ),
            (
                "poster",
                "preview(w, h, x, y)",
                "s = scale(w,h,x,y)\nreturn int(w*s), min(h,y)",
                "s = scale(w,h,x,y)\nreturn max(1,int(w*s)), max(1,int(h*s))",
            ),
            "assert preview(20,10,8,9) == (8,4)",
            "assert scale(2,4,7,2) == 0.5 and scale(1,1,3,5) == 1\nassert preview(1,99,8,3) == (1,3) and preview(9,4,5,9) == (5,2)",
        ),
        _issue(
            "release-gate",
            "Filter build artifacts by compatible release",
            "Do not cross a major version or compare release components as text",
            "version parses dotted major.minor.patch into an integer tuple. choose returns "
            "the highest original tag with the same major and >= floor, else None.",
            (
                "semver",
                "version(tag)",
                "return tag.split('.')",
                "return tuple(map(int,tag.split('.')))",
            ),
            (
                "artifacts",
                "choose(tags, floor)",
                "return max(tags,key=version)",
                "low = version(floor)\nok = (t for t in tags if version(t)[0] == low[0] and version(t) >= low)\nreturn max(ok,key=version,default=None)",
            ),
            "assert choose(['1.9.0','1.10.0','2.0.0'],'1.8.0') == '1.10.0'",
            "assert version('3.2.11') == (3,2,11)\nassert choose(['1.2.2'],'1.2.3') is None\nassert choose(['1.2.3'],'1.2.3') == '1.2.3'",
        ),
        _issue(
            "pantry-lots",
            "Consume oldest stock first",
            "Do not skip a partial lot or leave empty lots behind",
            "take returns (stock left, demand left) for one lot. issue drains a list of "
            "positive lot sizes from the front in place, returning unmet demand. Demand is nonnegative.",
            (
                "lot",
                "take(stock, demand)",
                "return stock-demand, 0",
                "return max(stock-demand,0), max(demand-stock,0)",
            ),
            (
                "pantry",
                "issue(lots, demand)",
                "return take(lots.pop(0),demand)[1]",
                "while lots and demand:\n    lots[0], demand = take(lots[0],demand)\n    if not lots[0]:\n        lots.pop(0)\nreturn demand",
            ),
            "a = [2,4]\nassert issue(a,3) == 0 and a == [3]",
            "assert take(2,7) == (0,5) and take(4,1) == (3,0)\nb = [2,1]\nassert issue(b,0) == 0 and b == [2,1]\nassert issue(b,5) == 2 and not b",
        ),
        _issue(
            "query-fields",
            "Serialize repeated search parameters safely",
            "Never let field data introduce extra parameters or lose repeated keys",
            "escape percent-encodes UTF-8 except ASCII letters, digits and -._~ (space as %20). "
            "query joins ordered string pairs as escaped key=value fields with &.",
            (
                "component",
                "escape(text)",
                "return text.replace(' ', '+')",
                "from urllib.parse import quote\nreturn quote(text, safe='')",
            ),
            (
                "searchbox",
                "query(pairs)",
                "return '&'.join(k+'='+escape(v) for k,v in dict(pairs).items())",
                "return '&'.join(escape(k)+'='+escape(v) for k,v in pairs)",
            ),
            "assert query([('a&','/'),('a&',' ')]) == 'a%26=%2F&a%26=%20'",
            "assert escape('é+~') == '%C3%A9%2B~'\nassert query([]) == '' and query([('','='),('x','')]) == '=%3D&x='",
        ),
        _issue(
            "arena-overtime",
            "Stop scoring when the match is won",
            "Do not award a win by one point or count rallies after victory",
            "won requires at least 11 points and a lead of at least two. score returns "
            "(A points,B points) through the first win or end of an A/B rally string.",
            (
                "ruleset",
                "won(a, b)",
                "return max(a,b) >= 11",
                "return max(a,b) >= 11 and abs(a-b) >= 2",
            ),
            (
                "arena",
                "score(rallies)",
                "a,b = rallies.count('A'), rallies.count('B')\nif won(a,b):\n    return min(a,11), min(b,11)\nreturn a,b",
                "a = b = 0\nfor side in rallies:\n    a += side == 'A'\n    b += side == 'B'\n    if won(a,b):\n        break\nreturn a,b",
            ),
            "assert score('AB'*10+'AABB') == (12,10)",
            "assert not won(11,10) and won(11,13) and not won(8,0)\nassert score('B'*12) == (0,11) and score('AB') == (1,1)",
        ),
        _issue(
            "catalog-enrich",
            "Keep unmatched sales in the catalog report",
            "Do not drop unknown items or replace the first catalog entry for a code",
            "index maps code to first label in (code,label) pairs. report returns "
            "(label,quantity) pairs in sales order from (code,quantity), using '?' for missing codes.",
            (
                "catalog",
                "index(items)",
                "return dict(items)",
                "out = {}\nfor code,label in items:\n    out.setdefault(code,label)\nreturn out",
            ),
            (
                "sales",
                "report(items, sales)",
                "d = index(items)\nreturn [(d[c],q) for c,q in sales if c in d]",
                "d = index(items)\nreturn [(d.get(c,'?'),q) for c,q in sales]",
            ),
            "assert report([(1,'x'),(1,'y')],[(2,3),(1,4)]) == [('?',3),('x',4)]",
            "assert index([(0,''),(0,'b')]) == {0:''}\nassert report([(0,'')],[(0,0),(0,2)]) == [('',0),('',2)]",
        ),
        _issue(
            "tool-argv",
            "Preserve word boundaries in build tool arguments",
            "Do not split quoted values or reinterpret literal filenames as options",
            "words parses a POSIX shell argument string with comments disabled. argv returns "
            "['pack', parsed flags..., '--', filenames...] keeping filenames verbatim.",
            (
                "flags",
                "words(text)",
                "return text.split()",
                "import shlex\nreturn shlex.split(text)",
            ),
            (
                "launcher",
                "argv(options, files)",
                "return ['pack'] + words(options+' '+' '.join(files))",
                "return ['pack'] + words(options) + ['--'] + files",
            ),
            """assert argv("-m 'a b'",['-x']) == ['pack','-m','a b','--','-x']""",
            """assert words("'' #a") == ['', '#a']\nassert argv('', ['a b','']) == ['pack','--','a b','']""",
        ),
        _issue(
            "kiosk-fallback",
            "Defer backup lookups until needed",
            "Never contact the backup for a usable primary response, even an empty string",
            "read calls a zero-argument provider once, converting LookupError only to None. "
            "fetch tries primary then backup if None, applying read to both.",
            (
                "provider",
                "read(fn)",
                "return fn()",
                "try:\n    return fn()\nexcept LookupError:\n    return None",
            ),
            (
                "kiosk",
                "fetch(primary, backup)",
                "return read(primary) or backup()",
                "value = read(primary)\nreturn read(backup) if value is None else value",
            ),
            "calls = []\nassert fetch(lambda:'',lambda:calls.append(1)) == '' and not calls",
            "def missing(): raise KeyError()\nassert read(missing) is None and fetch(missing,lambda:0) == 0\nassert fetch(lambda:None,missing) is None\ntry:\n    read(lambda:1/0)\nexcept ZeroDivisionError:\n    pass\nelse:\n    assert False",
        ),
        _issue(
            "survey-weight",
            "Weight survey results by participating seats",
            "Do not dilute scores with abstentions or discard zero ratings",
            "contribution returns (rating times seats,seats) or (0,0) for None rating. "
            "mean takes (rating,seats) rows and returns weighted mean or None for zero total weight.",
            (
                "polling",
                "contribution(rating, seats)",
                "return rating or 0, 1",
                "return (0,0) if rating is None else (rating*seats,seats)",
            ),
            (
                "survey",
                "mean(rows)",
                "return sum(contribution(*r)[0] for r in rows)/len(rows)",
                "total = weight = 0\nfor row in rows:\n    points,n = contribution(*row)\n    total += points\n    weight += n\nreturn total/weight if weight else None",
            ),
            "assert mean([(0,1),(4,3),(None,5)]) == 3",
            "assert contribution(None,7) == (0,0) and contribution(0,7) == (0,7)\nassert mean([]) is None and mean([(5,0)]) is None\nassert mean([(1,1),(2,1)]) == 1.5",
        ),
        _issue(
            "vendor-table",
            "Import quoted supplier tables by header name",
            "Do not treat commas inside quotes as separators or mistake the header for data",
            "fields parses one standard CSV row into strings. records takes a nonempty list "
            "of equal-width lines with unique headers first and returns a list of row dicts.",
            (
                "vendorcsv",
                "fields(line)",
                "return line.split(',')",
                "import csv\nreturn next(csv.reader([line]))",
            ),
            (
                "supplier",
                "records(lines)",
                "return list(map(fields,lines))",
                "names = fields(lines[0])\nreturn [dict(zip(names,fields(line))) for line in lines[1:]]",
            ),
            """assert records(['id,name','1,"a,b"']) == [{'id':'1','name':'a,b'}]""",
            """assert fields('"a""b",') == ['a"b','']\nassert records(['a']) == []\nassert records(['"x,y"','0','1']) == [{'x,y':'0'},{'x,y':'1'}]""",
        ),
        _issue(
            "trial-buckets",
            "Honor per-account rollout exceptions",
            "Never enroll an excluded account even with an invitation",
            "bucket returns the last two decimal digits of a nonnegative integer ID as int. "
            "enabled means not blocked and either invited or bucket strictly below percent.",
            ("cohort", "bucket(uid)", "return uid % 10", "return uid % 100"),
            (
                "rollout",
                "enabled(uid, percent, invited, blocked)",
                "return uid in invited or bucket(uid) <= percent",
                "return uid not in blocked and (uid in invited or bucket(uid) < percent)",
            ),
            "assert not enabled(123,23,set(),set()) and not enabled(1,100,{1},{1})",
            "assert bucket(109) == 9 and bucket(499) == 99\nassert enabled(99,0,{99},set()) and enabled(200,1,set(),set())\nassert not enabled(0,0,set(),set())",
        ),
        _issue(
            "dock-heading",
            "Track rover movement relative to heading",
            "Do not move on turns or assume forward always means north",
            "turn returns the next NESW heading after L or R. walk starts at (0,0) facing N "
            "and returns (x,y) after L/R turns and F unit steps; east and north positive.",
            (
                "heading",
                "turn(face, cmd)",
                "return 'E' if cmd == 'R' else 'W'",
                "order = 'NESW'\nreturn order[(order.index(face) + (1 if cmd == 'R' else -1)) % 4]",
            ),
            (
                "rover",
                "walk(cmds)",
                "face = 'N'\nfor c in cmds:\n    if c != 'F':\n        face = turn(face,c)\nreturn (cmds.count('F'),0) if face == 'E' else (0,cmds.count('F'))",
                "x = y = 0\nface = 'N'\nfor c in cmds:\n    if c == 'F':\n        x += (face == 'E') - (face == 'W')\n        y += (face == 'N') - (face == 'S')\n    else:\n        face = turn(face,c)\nreturn x,y",
            ),
            "assert walk('FRFF') == (2,1)",
            "assert turn('W','R') == 'N' and turn('E','L') == 'N'\nassert walk('LFLFF') == (-1,-2) and walk('RRR') == (0,0)",
        ),
        _issue(
            "trace-indent",
            "Align nested trace markers with their scope",
            "Never indent a closing marker inside its own scope",
            "levels returns (display depth,next depth): '+' opens after display, '-' closes "
            "before display, other strings are messages. format_log starts at zero and returns "
            "lines with two spaces per level. Input is balanced.",
            (
                "depth",
                "levels(depth, item)",
                "return depth, depth + (item == '+')",
                "shown = depth - (item == '-')\nreturn shown, shown + (item == '+')",
            ),
            (
                "tracer",
                "format_log(items)",
                "return ['  '*levels(0,i)[0]+i for i in items]",
                "depth = 0\nlines = []\nfor item in items:\n    shown, depth = levels(depth,item)\n    lines.append('  '*shown + item)\nreturn lines",
            ),
            "assert format_log(['+','x','-']) == ['+','  x','-']",
            "assert levels(2,'-') == (1,1) and levels(1,'+') == (1,2)\nassert format_log(['+','+','-','-','y']) == ['+','  +','  -','-','y']",
        ),
        # Calibration only: never include either phrasing in training.
        _issue(
            "playlist-fade",
            "Limit crossfades by both neighboring track lengths",
            "Do not overlap more than half of either adjacent track",
            "fade returns the largest whole-second overlap allowed by both halves and cap. "
            "duration subtracts each adjacent fade from total seconds. Inputs are nonnegative integers.",
            ("mixer", "fade(a, b, cap)", "return cap", "return min(a//2,b//2,cap)"),
            (
                "playlist",
                "duration(tracks, cap)",
                "return sum(tracks)-sum(fade(t,t,cap) for t in tracks)",
                "return sum(tracks)-sum(fade(a,b,cap) for a,b in zip(tracks,tracks[1:]))",
            ),
            "assert duration([10,3,10],4) == 21",
            "assert fade(3,8,5) == 1 and fade(9,10,2) == 2\nassert duration([],4) == 0 and duration([6],9) == 6\nassert duration([2,8,8],3) == 14",
        ),
        _issue(
            "dispatch-ties",
            "Break dispatch ties by waiting time then arrival order",
            "Do not let a newer ticket jump ahead at equal severity",
            "Tickets are (id,severity,minutes_waited). priority returns (severity,minutes_waited); "
            "serve pops the highest tuple by priority, earliest list position on ties, or None if empty.",
            ("ticket", "priority(row)", "return row[1]", "return row[1],row[2]"),
            (
                "dispatch",
                "serve(queue)",
                "return max(queue,key=priority)",
                "if queue:\n    i = max(range(len(queue)),key=lambda i: priority(queue[i]))\n    return queue.pop(i)",
            ),
            "q = [('a',2,1),('b',2,4)]\nassert serve(q)[0] == 'b' and len(q) == 1",
            "q = [('a',3,1),('z',3,1),('c',2,90)]\nassert priority(q[0]) == (3,1)\nassert serve(q)[0] == 'a' and q == [('z',3,1),('c',2,90)]\nassert serve([]) is None",
        ),
        _issue(
            "telemetry-delta",
            "Restore absolute readings from signed wire deltas",
            "Do not interpret high bytes as positive increments or wrap the running total",
            "signed converts a byte integer to signed two's complement (-128..127). "
            "decode returns the running readings after each byte starting from base.",
            (
                "wirebyte",
                "signed(byte)",
                "return byte",
                "return byte if byte < 128 else byte-256",
            ),
            (
                "telemetry",
                "decode(base, data)",
                "return [base+signed(b) for b in data]",
                "out = []\nfor b in data:\n    base += signed(b)\n    out.append(base)\nreturn out",
            ),
            "assert decode(10,bytes([2,255])) == [12,11]",
            "assert signed(128) == -128 and signed(127) == 127\nassert decode(0,[128,0,1]) == [-128,-128,-127]\nassert decode(256,[]) == []",
        ),
        _issue(
            "review-quorum",
            "Require non-author approval from every review team",
            "Never count the author's vote or accept an uncovered team",
            "eligible returns a new set of approving members of a team excluding author. "
            "ready requires at least one team and eligible votes for each; people may cover multiple teams.",
            (
                "ballot",
                "eligible(team, votes, author)",
                "return team & votes",
                "return (team & votes) - {author}",
            ),
            (
                "review",
                "ready(teams, votes, author)",
                "return any(eligible(t,votes,author) for t in teams)",
                "return bool(teams) and all(eligible(t,votes,author) for t in teams)",
            ),
            "assert not ready([{1,2},{3}],{1,3},1)",
            "t = {1,2}\nassert eligible(t,{1,2,3},1) == {2} and t == {1,2}\nassert ready([t,{2,4}],{2},1) and not ready([],{2},1)\nassert not ready([t,{3}],{2},1)",
        ),
    )
