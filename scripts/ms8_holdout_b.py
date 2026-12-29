"""Independent paired maintenance issues for two-module protocol changes."""

from textwrap import dedent

from .ms8_cases import Case


def _case(key, direct, negative, contract, starter, public, hidden, solution):
    def clean(source):
        return dedent(source).strip()

    def modules(pair):
        return {name: clean(source) for name, source in pair.items()}

    return Case(
        key=f"hb-{key}",
        plain=f"{direct} {contract}",
        negative=f"{negative} {contract}",
        files=modules(starter),
        public=clean(public),
        hidden=clean(hidden),
        solution=modules(solution),
    )


def cases() -> tuple[Case, ...]:
    return (
        _case(
            "cursor",
            "Support the new search pagination envelope.",
            "Do not assume every search response uses legacy pagination.",
            "unpack returns an (items, cursor) tuple. Legacy responses have hits and optional after; "
            "if data is present use data.rows and optional data.next instead, ignoring all legacy fields. "
            "Missing cursors mean None. follow returns a fresh query dict preserving filters but replacing "
            "any old after with the decoded cursor. Remove after only for None; cursors are opaque.",
            {
                "results": """
                    def unpack(reply):
                        return reply['hits'], reply.get('after')
                """,
                "paging": """
                    from results import unpack

                    def follow(query, reply):
                        _, token = unpack(reply)
                        return dict(query, after=token) if token else query
                """,
            },
            """
                from results import unpack
                from paging import follow
                page = {'data': {'rows': [3], 'next': 'b'}}
                assert unpack(page) == ([3], 'b')
                assert follow({'q': 'x'}, page) == {'q': 'x', 'after': 'b'}
            """,
            """
                from results import unpack
                from paging import follow
                assert follow({}, {'hits': [], 'after': ''}) == {'after': ''}
                assert unpack({'hits': [1]}) == ([1], None)
                old = {'after': 'a', 'limit': 2}
                mixed = {'hits': [4], 'after': 'c', 'data': {'rows': []}}
                assert unpack(mixed) == ([], None)
                assert follow(old, mixed) == {'limit': 2}
                assert old == {'after': 'a', 'limit': 2}
                assert follow(old, {'hits': [], 'after': 0}) == {'limit': 2, 'after': 0}
                q = {}
                assert follow(q, {'hits': []}) is not q
            """,
            {
                "results": """
                    def unpack(reply):
                        if 'data' in reply:
                            data = reply['data']
                            return data['rows'], data.get('next')
                        return reply['hits'], reply.get('after')
                """,
                "paging": """
                    from results import unpack

                    def follow(query, reply):
                        _, token = unpack(reply)
                        out = query.copy()
                        if token is None:
                            out.pop('after', None)
                        else:
                            out['after'] = token
                        return out
                """,
            },
        ),
        _case(
            "quota",
            "Introduce typed worker limits.",
            "Do not coerce arbitrary configuration values into worker limits.",
            "limit accepts exact ints 0 through 64 or the exact string 'auto' (return None); "
            "raise ValueError otherwise. workers reads the workers key from a dict, defaulting to auto "
            "only when absent. Auto uses the supplied positive CPU count capped at 16. Explicit limits "
            "are independent of CPU count and zero disables processing.",
            {
                "limits": "def limit(value):\n    return int(value)",
                "pool": """
                    from limits import limit

                    def workers(config, cpus):
                        return limit(config.get('workers') or cpus)
                """,
            },
            """
                from limits import limit
                from pool import workers
                assert limit('auto') is None
                assert workers({}, 48) == 16
                assert workers({'workers': 0}, 4) == 0
            """,
            """
                from limits import limit
                from pool import workers
                for bad in (True, False, 1.0, '1', None, -1, 65, 'AUTO', []):
                    for f in (limit, lambda x: workers({'workers': x}, 3)):
                        try:
                            f(bad)
                        except ValueError:
                            continue
                        assert False
                assert limit(0) == 0
                assert workers({'workers': 64}, 1) == 64
                assert workers({'workers': 'auto'}, 2) == 2
            """,
            {
                "limits": """
                    def limit(value):
                        if value == 'auto':
                            return None
                        if type(value) is int and 0 <= value <= 64:
                            return value
                        raise ValueError(value)
                """,
                "pool": """
                    from limits import limit

                    def workers(config, cpus):
                        n = limit(config.get('workers', 'auto'))
                        return min(cpus, 16) if n is None else n
                """,
            },
        ),
        _case(
            "contact",
            "Migrate address books to nested contact records.",
            "Do not keep emitting flat address-book records.",
            "upgrade returns a new dict with schema set to 2 and a fresh contact dict (default empty). "
            "Move top-level email and phone into contact, with existing nested keys winning even when null. "
            "Preserve unrelated fields at both levels and leave inputs untouched. addresses upgrades each "
            "record and returns nonempty string emails once each, in first-seen order, case sensitive.",
            {
                "profile": """
                    def upgrade(row):
                        return dict(row, schema=1)
                """,
                "mailing": """
                    from profile import upgrade

                    def addresses(rows):
                        return [upgrade(r)['email'] for r in rows]
                """,
            },
            """
                from profile import upgrade
                from mailing import addresses
                assert upgrade({'email': 'a'}) == {'schema': 2, 'contact': {'email': 'a'}}
                assert addresses([{'contact': {'email': 'b'}}, {'email': 'b'}]) == ['b']
            """,
            """
                from profile import upgrade
                from mailing import addresses
                assert upgrade({}) == {'schema': 2, 'contact': {}}
                row = {'email': 'old', 'phone': '', 'id': 1, 'contact': {'email': None, 'ext': 0}}
                out = upgrade(row)
                assert out == {'id': 1, 'schema': 2, 'contact': {'phone': '', 'email': None, 'ext': 0}}
                assert out['contact'] is not row['contact'] and upgrade(out) == out
                assert row == {'email': 'old', 'phone': '', 'id': 1, 'contact': {'email': None, 'ext': 0}}
                assert addresses([row, {}, *({'email': e} for e in ('z', 2, '', 'A', 'z', 'a'))]) == ['z', 'A', 'a']
            """,
            {
                "profile": """
                    def upgrade(row):
                        contact = row.get('contact', {}).copy()
                        out = dict(row, schema=2, contact=contact)
                        for key in ('email', 'phone'):
                            if key in out:
                                contact.setdefault(key, out.pop(key))
                        return out
                """,
                "mailing": """
                    from profile import upgrade

                    def addresses(rows):
                        emails = (upgrade(r)['contact'].get('email') for r in rows)
                        return list(dict.fromkeys(e for e in emails if isinstance(e, str) and e))
                """,
            },
        ),
        _case(
            "netstring",
            "Switch the event stream to length-prefixed UTF-8 frames.",
            "Do not rely on delimiter-only framing for the event stream.",
            "frame encodes one string as bytes: canonical ASCII decimal UTF-8 byte count (no leading "
            "zeros except zero itself), colon, UTF-8 payload, comma. read takes bytes and returns a list "
            "of decoded strings for the entire concatenation, possibly empty. Reject malformed lengths, "
            "invalid UTF-8, truncation, bad terminators and trailing junk with ValueError.",
            {
                "sender": "def frame(text):\n    return text.encode() + b','",
                "receiver": "def read(blob):\n    return blob.decode().split(',')[:-1]",
            },
            """
                from sender import frame
                from receiver import read
                assert frame('hi') == b'2:hi,'
                assert read(b'2:hi,1:x,') == ['hi', 'x']
            """,
            r"""
                from sender import frame
                from receiver import read
                assert frame('é') == b'2:\xc3\xa9,'
                assert frame('') == b'0:,' and read(b'') == []
                assert read(b'0:,2:,:,2:\xc3\xa9,') == ['', ',:', 'é']
                assert read(frame('a' * 12)) == ['a' * 12]
                for bad in (b'00:,', b'+1:x,', b' 1:x,', b':,', b'1:', b'0:;', b'0:,x', b'1:\xff,', b'2:x,'):
                    try:
                        read(bad)
                    except ValueError:
                        continue
                    assert False
            """,
            {
                "sender": """
                    def frame(text):
                        data = text.encode()
                        return str(len(data)).encode() + b':' + data + b','
                """,
                "receiver": """
                    def read(blob):
                        out = []
                        pos = 0
                        while pos < len(blob):
                            mark = blob.index(b':', pos)
                            size = blob[pos:mark]
                            if not size.isdigit() or (len(size) > 1 and size.startswith(b'0')):
                                raise ValueError('length')
                            end = mark + 1 + int(size)
                            if blob[end:end+1] != b',':
                                raise ValueError('terminator')
                            out.append(blob[mark+1:end].decode())
                            pos = end + 1
                        return out
                """,
            },
        ),
        _case(
            "callback",
            "Adapt notification hooks to the keyword-only callback API.",
            "Do not assume all notification hooks accept a positional body.",
            "invoke calls a hook with keywords body and source if its signature can bind both, otherwise "
            "with just the body positionally. Prefer keywords when both work. Return the hook result; "
            "never retry after entering a hook. Hooks are inspectable Python callables. broadcast invokes "
            "each hook in order and returns a list of results, omitting only NotImplemented. Propagate exceptions.",
            {
                "adapter": "def invoke(hook, body, source):\n    return hook(body)",
                "notices": """
                    from adapter import invoke

                    def broadcast(hooks, body, source):
                        return [invoke(h, body, source) for h in hooks]
                """,
            },
            """
                from adapter import invoke
                from notices import broadcast
                def new(*, source, body):
                    return source + body
                assert invoke(new, 'x', 's') == 'sx'
                assert broadcast([new, lambda x: NotImplemented], 'y', 'm') == ['my']
            """,
            """
                from adapter import invoke
                from notices import broadcast
                assert invoke(lambda *a, **k: k, 1, 2) == {'body': 1, 'source': 2}
                def old(body, /):
                    return body
                assert broadcast([old, lambda x: None, lambda x: 0], False, 1) == [False, None, 0]
                seen = []
                def broken(body, source=None):
                    seen.append(source)
                    raise TypeError('inside')
                try:
                    broadcast([broken, broken], 0, 1)
                except TypeError as exc:
                    assert str(exc) == 'inside'
                else:
                    assert False
                assert seen == [1]
            """,
            {
                "adapter": """
                    from inspect import signature

                    def invoke(hook, body, source):
                        try:
                            signature(hook).bind(body=body, source=source)
                        except TypeError:
                            return hook(body)
                        return hook(body=body, source=source)
                """,
                "notices": """
                    from adapter import invoke

                    def broadcast(hooks, body, source):
                        results = (invoke(h, body, source) for h in hooks)
                        return [r for r in results if r is not NotImplemented]
                """,
            },
        ),
        _case(
            "headers",
            "Preserve repeated metadata in the new header API.",
            "Do not collapse repeated metadata into a single header value.",
            "collect accepts an iterable of ASCII (name, value) string pairs, returning a dict of lowercase "
            "names to lists of values in input order. Trim only outer spaces and tabs from values. "
            "Reject CR or LF anywhere in either field with ValueError. request_id uses collect and returns "
            "the sole x-request-id value, None if missing, or raises ValueError for repeats, even identical ones.",
            {
                "metadata": "def collect(pairs):\n    return dict(pairs)",
                "traceid": """
                    from metadata import collect

                    def request_id(pairs):
                        return collect(pairs).get('x-request-id')
                """,
            },
            """
                from metadata import collect
                from traceid import request_id
                assert collect([('A', ' x '), ('a', 'y')]) == {'a': ['x', 'y']}
                assert request_id([('X-Request-Id', ' z')]) == 'z'
            """,
            r"""
                from metadata import collect
                from traceid import request_id
                assert request_id([]) is None
                assert request_id([('x-request-id', '')]) == ''
                assert collect(iter([('X', '\t a  b\v ')])) == {'x': ['a  b\v']}
                for fn, pairs in [(request_id, [('X-Request-ID', '1'), ('x-request-id', '1')]),
                                  (collect, [('a\r', 'x')]), (collect, [('a', '\nx')]),
                                  (request_id, [('other', 'x\r')])]:
                    try:
                        fn(pairs)
                    except ValueError:
                        continue
                    assert False
            """,
            {
                "metadata": r"""
                    def collect(pairs):
                        out = {}
                        for name, value in pairs:
                            if '\r' in name + value or '\n' in name + value:
                                raise ValueError('line break')
                            out.setdefault(name.lower(), []).append(value.strip(' \t'))
                        return out
                """,
                "traceid": """
                    from metadata import collect

                    def request_id(pairs):
                        ids = collect(pairs).get('x-request-id', [])
                        if len(ids) > 1:
                            raise ValueError('duplicate')
                        return ids[0] if ids else None
                """,
            },
        ),
        _case(
            "handshake",
            "Negotiate compatible protocol revisions.",
            "Do not require identical protocol revision strings.",
            "parse takes a string major.minor and returns two ints as a tuple. Require exactly two "
            "ASCII decimal components of one to three digits each, allowing leading zeros; otherwise "
            "raise ValueError. agree takes two lists of such strings advertising maximum minor versions "
            "per major. For each side use the largest minor per major. Return the highest shared major "
            "and the lower of its two maxima as a canonical dotted string, or None if disjoint. Validate all offers.",
            {
                "revision": "def parse(text):\n    return tuple(map(int, text.split('.')))",
                "session": """
                    from revision import parse

                    def agree(local, remote):
                        return max(set(local) & set(remote), key=parse, default=None)
                """,
            },
            """
                from revision import parse
                from session import agree
                assert parse('1.20') == (1, 20)
                assert agree(['1.4', '2.3'], ['2.1']) == '2.1'
            """,
            """
                from revision import parse
                from session import agree
                assert parse('000.009') == (0, 9)
                assert agree(['2.0'], ['3.0']) is None
                assert agree(['10.12', '10.2', '9.8'], ['9.8', '010.010', '10.1']) == '10.10'
                assert agree(['0.0'], ['0.9']) == '0.0'
                for bad in ('1', '1.2.3', '1.', '１.0', '1.+2', '0.1234', '1.0 '):
                    for fn in (parse, lambda x: agree([], ['1.1', x])):
                        try:
                            fn(bad)
                        except ValueError:
                            continue
                        assert False
            """,
            {
                "revision": """
                    def parse(text):
                        parts = text.split('.')
                        if len(parts) != 2 or not all(p.isascii() and p.isdigit() and len(p) <= 3 for p in parts):
                            raise ValueError(text)
                        return tuple(map(int, parts))
                """,
                "session": """
                    from revision import parse

                    def maxima(offers):
                        out = {}
                        for major, minor in map(parse, offers):
                            out[major] = max(out.get(major, 0), minor)
                        return out

                    def agree(local, remote):
                        a, b = maxima(local), maxima(remote)
                        shared = a.keys() & b.keys()
                        if shared:
                            m = max(shared)
                            return f'{m}.{min(a[m], b[m])}'
                """,
            },
        ),
        _case(
            "invoice",
            "Add exact per-line rounding to the invoice import.",
            "Do not round invoice totals after adding unrounded prices.",
            "cents takes a signed decimal dollar string (optional minus, one to twelve ASCII integer "
            "digits, optional dot with one to four ASCII fractional digits). Reject other strings with "
            "ValueError. Return integer cents rounded to nearest, ties away from zero. total takes an "
            "iterable of (unit price string, integer quantity) pairs and returns integer cents, rounding "
            "each unit price before multiplying. Validate even zero-quantity lines.",
            {
                "price": "def cents(text):\n    return round(float(text) * 100)",
                "invoice": "def total(lines):\n    return round(sum(float(p) * q for p, q in lines) * 100)",
            },
            """
                from price import cents
                from invoice import total
                assert cents('1.005') == 101
                assert total([('0.004', 3)]) == 0
            """,
            """
                from price import cents
                from invoice import total
                assert cents('-0.005') == -1
                assert cents('999999999999.9949') == 99999999999999
                assert cents('01.2') == 120 and cents('7') == 700
                assert type(cents('1')) is int and type(total([])) is int
                assert total(iter([('-0.015', 2), ('1.5', -1)])) == -154
                for bad in ('+1', '1.', '.5', '1e1', '１', '1.00000', '1 ', '1000000000000'):
                    for fn in (cents, lambda x: total([(x, 0)])):
                        try:
                            fn(bad)
                        except ValueError:
                            continue
                        assert False
            """,
            {
                "price": r"""
                    import re
                    from decimal import Decimal, ROUND_HALF_UP

                    def cents(text):
                        if not re.fullmatch(r'-?[0-9]{1,12}(?:\.[0-9]{1,4})?', text):
                            raise ValueError(text)
                        return int((Decimal(text) * 100).to_integral_value(rounding=ROUND_HALF_UP))
                """,
                "invoice": """
                    from price import cents

                    def total(lines):
                        return sum(cents(p) * q for p, q in lines)
                """,
            },
        ),
        _case(
            "overlay",
            "Implement recursive settings patches with deletion.",
            "Do not treat settings patches as shallow updates.",
            "merge works on JSON values: a non-dict patch replaces the base wholesale; a dict patch "
            "starts from the base dict (otherwise empty), deletes keys with null patch values if present "
            "and recursively merges the rest. resolve applies an iterable of patches in order to defaults. "
            "Both functions return independent deep copies, even with no patches, and leave inputs untouched.",
            {
                "overlay": "def merge(base, patch):\n    return {**base, **patch}",
                "settings": """
                    from overlay import merge

                    def resolve(defaults, patches):
                        combined = {}
                        for patch in patches:
                            combined.update(patch)
                        return merge(defaults, combined)
                """,
            },
            """
                from overlay import merge
                from settings import resolve
                assert merge({'a': 1}, {'a': None}) == {}
                assert resolve({}, [{'a': {'b': 1}}, {'a': {'c': 2}}]) == {'a': {'b': 1, 'c': 2}}
            """,
            """
                from overlay import merge
                from settings import resolve
                assert merge(1, {'x': None}) == {}
                assert merge({}, None) is None
                assert resolve({'a': {'old': 1}}, iter([{'a': None}, {'a': {}}])) == {'a': {}}
                assert resolve({}, [[], False]) is False
                base, patch = {'a': [[]]}, {'b': [None]}
                out = merge(base, patch)
                out['a'][0].append(1)
                out['b'].clear()
                resolve(base, [])['a'][0].append(2)
                assert base == {'a': [[]]} and patch == {'b': [None]}
            """,
            {
                "overlay": """
                    from copy import deepcopy

                    def merge(base, patch):
                        if not isinstance(patch, dict):
                            return deepcopy(patch)
                        out = deepcopy(base) if isinstance(base, dict) else {}
                        for k, v in patch.items():
                            if v is None:
                                out.pop(k, None)
                            else:
                                out[k] = merge(out.get(k), v)
                        return out
                """,
                "settings": """
                    from copy import deepcopy
                    from overlay import merge

                    def resolve(defaults, patches):
                        current = deepcopy(defaults)
                        for patch in patches:
                            current = merge(current, patch)
                        return current
                """,
            },
        ),
        _case(
            "expiry",
            "Support absolute expiry in version 2 cache entries.",
            "Do not interpret version 2 expiry as a relative lifetime.",
            "deadline takes an entry dict. Missing version means 1: add ttl to created. Version 2 uses "
            "expires directly. Missing or null lifetime in the selected format means no deadline (None); "
            "ignore the other format. Times are integer seconds. Reject integer versions other than 1 or 2 "
            "with ValueError. live returns a new dict of the original entries keyed as before, retaining "
            "only those with no deadline or a deadline strictly later than now.",
            {
                "expiry": "def deadline(entry):\n    return entry['created'] + entry['ttl']",
                "cacheview": """
                    from expiry import deadline

                    def live(cache, now):
                        return {k: v for k, v in cache.items() if deadline(v) >= now}
                """,
            },
            """
                from expiry import deadline
                from cacheview import live
                item = {'version': 2, 'expires': 9}
                assert deadline(item) == 9
                assert live({'x': item}, 9) == {}
            """,
            """
                from expiry import deadline
                from cacheview import live
                assert deadline({'version': 2, 'expires': 0, 'created': 9, 'ttl': 2}) == 0
                assert deadline({'version': 1, 'created': -1, 'ttl': 0}) == -1
                assert deadline({'created': 1, 'ttl': 3, 'expires': 9}) == 4
                cache = {'a': {'version': 2, 'ttl': 0}, 'b': {'ttl': None}, 'c': {'created': 2, 'ttl': 0}}
                result = live(cache, 1)
                assert result == cache and result is not cache and result['a'] is cache['a']
                assert set(live(cache, 2)) == {'a', 'b'} and len(cache) == 3
                try:
                    deadline({'version': 3})
                except ValueError:
                    pass
                else:
                    assert False
            """,
            {
                "expiry": """
                    def deadline(entry):
                        version = entry.get('version', 1)
                        if version == 2:
                            return entry.get('expires')
                        if version != 1:
                            raise ValueError(version)
                        ttl = entry.get('ttl')
                        return None if ttl is None else entry['created'] + ttl
                """,
                "cacheview": """
                    from expiry import deadline

                    def live(cache, now):
                        out = {}
                        for key, item in cache.items():
                            end = deadline(item)
                            if end is None or now < end:
                                out[key] = item
                        return out
                """,
            },
        ),
        _case(
            "capabilities",
            "Preserve future feature bits across capability edits.",
            "Do not discard unknown feature bits when editing capabilities.",
            "split takes an exact int byte (0..255), returning a tuple of a set of enabled names and "
            "the remaining unknown-bit integer. Known masks are read=1, write=2, audit=8. update takes "
            "a byte and a dict of named boolean overrides and returns the new integer, preserving every "
            "unspecified bit. Raise ValueError for invalid bytes, unknown names or non-bool overrides.",
            {
                "features": """
                    def split(mask):
                        return {n for n, bit in [('read', 1), ('write', 2)] if mask & bit}, 0
                """,
                "editor": """
                    def update(mask, changes):
                        return int(changes.get('read', False)) + 2 * int(changes.get('write', False))
                """,
            },
            """
                from features import split
                from editor import update
                assert split(13) == ({'audit', 'read'}, 4)
                assert update(5, {'write': True}) == 7
            """,
            """
                from features import split
                from editor import update
                assert split(4) == (set(), 4)
                assert split(255) == ({'read', 'write', 'audit'}, 244)
                assert update(255, {'audit': False, 'read': False}) == 246
                assert update(0, {'audit': True}) == 8
                assert update(2, {'write': True, 'read': False}) == 2
                for bad in (True, 1.0, -1, 256):
                    for fn in (split, lambda x: update(x, {})):
                        try:
                            fn(bad)
                        except ValueError:
                            continue
                        assert False
                for bad in ({'read': 1}, {'write': None}, {'other': False}):
                    try:
                        update(0, bad)
                    except ValueError:
                        continue
                    assert False
            """,
            {
                "features": """
                    BITS = {'read': 1, 'write': 2, 'audit': 8}

                    def split(mask):
                        if type(mask) is not int or not 0 <= mask <= 255:
                            raise ValueError(mask)
                        return {n for n, bit in BITS.items() if mask & bit}, mask & ~sum(BITS.values())
                """,
                "editor": """
                    from features import BITS, split

                    def update(mask, changes):
                        split(mask)
                        for name, enabled in changes.items():
                            if name not in BITS or type(enabled) is not bool:
                                raise ValueError(name)
                            bit = BITS[name]
                            mask = mask | bit if enabled else mask & ~bit
                        return mask
                """,
            },
        ),
        _case(
            "columns",
            "Accept reordered sensor exports and legacy column aliases.",
            "Do not assume sensor exports have fixed column positions.",
            "layout takes a list of string headings. Strip surrounding whitespace and lowercase, then map "
            "device to sensor and reading to value. Return a dict from required names sensor and value "
            "to zero-based indices. Require each exactly once after normalization; ignore extra headings. "
            "decode takes headings and an iterable of row lists, returns (sensor, value) tuples in row order "
            "without converting cells. Require every row to match the full heading width. Raise ValueError "
            "on invalid headings even without rows, or on any bad row width.",
            {
                "columns": """
                    def layout(headings):
                        return {k: headings.index(k) for k in ('sensor', 'value')}
                """,
                "sensors": "def decode(headings, rows):\n    return [(r[0], r[1]) for r in rows]",
            },
            """
                from columns import layout
                from sensors import decode
                assert layout(['Reading', 'device']) == {'value': 0, 'sensor': 1}
                assert decode(['value', 'sensor'], [[3, 't']]) == [('t', 3)]
            """,
            """
                from columns import layout
                from sensors import decode
                h = ['x', ' DEVICE ', 'x', ' Value']
                assert layout(h) == {'sensor': 1, 'value': 3}
                assert decode(h, iter([[0, '', 1, None], [1, 'z', 2, '03']])) == [('', None), ('z', '03')]
                for bad in (['sensor', 'device', 'value'], ['value', ' sensor ', 'VALUE'], ['reading']):
                    for fn in (layout, lambda x: decode(x, [])):
                        try:
                            fn(bad)
                        except ValueError:
                            continue
                        assert False
                for row in ([1, 2], [1, 2, 3, 4]):
                    try:
                        decode(['sensor', 'value', 'x'], [[1, 2, 3], row])
                    except ValueError:
                        continue
                    assert False
            """,
            {
                "columns": """
                    def layout(headings):
                        aliases = {'device': 'sensor', 'reading': 'value'}
                        out = {}
                        for i, heading in enumerate(headings):
                            key = heading.strip().lower()
                            key = aliases.get(key, key)
                            if key in out:
                                raise ValueError(key)
                            if key in ('sensor', 'value'):
                                out[key] = i
                        if len(out) != 2:
                            raise ValueError('missing column')
                        return out
                """,
                "sensors": """
                    from columns import layout

                    def decode(headings, rows):
                        pos = layout(headings)
                        out = []
                        for row in rows:
                            if len(row) != len(headings):
                                raise ValueError('row width')
                            out.append((row[pos['sensor']], row[pos['value']]))
                        return out
                """,
            },
        ),
    )
