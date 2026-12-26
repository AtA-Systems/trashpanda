"""Original text repair exercises. Source strings are data, not host programs."""

from textwrap import indent


def _issue(signature, spec, body, fault, *examples):
    entry = 'tx_' + signature.split('(')[0]
    header = f'def tx_{signature}:\n'
    correct, buggy = fault
    solution = header + indent(body, '    ') + '\n'
    starter = header + indent(body.replace(correct, buggy, 1), '    ') + '\n'
    checks = ''.join(
        f"assert candidate({', '.join(map(repr, args))}) == {expected!r}\n"
        for *args, expected in examples
    )
    return entry, spec, starter, solution, checks


def cases() -> tuple[tuple[str, str, str, str, str], ...]:
    return (
        _issue(
            'setting(line)',
            'Split at the first equals sign and strip both sides. Return a (key, value) '
            'tuple, or None for a missing separator or blank key. Empty values are valid.',
            '''key, sep, value = line.partition('=')
if sep and key.strip():
    return key.strip(), value.strip()''',
            ('partition', 'rpartition'),
            (' id = a=b ', ('id', 'a=b')), (' =x', None), ('x=', ('x', '')), ('x', None),
        ),
        _issue(
            'suffix_chain(name)',
            'For a bare filename, return everything from the first dot after character '
            'zero, including dots. Return an empty string if there is no such dot.',
            """i = name.find('.', 1)
return name[i:] if i >= 0 else ''""",
            ('find', 'rfind'),
            ('a.tar.gz', '.tar.gz'), ('.login', ''), ('.env.dev', '.dev'), ('x.', '.'),
        ),
        _issue(
            'route_parts(path)',
            'Split a slash path into a list, ignoring empty parts and literal dots. '
            'Keep double dots and whitespace unchanged.',
            "return [p for p in path.split('/') if p and p != '.']",
            ("p != '.'", "not p.startswith('.')"),
            ('//a/./../b/', ['a', '..', 'b']), ('/', []), ('.x/ ', ['.x', ' ']),
        ),
        _issue(
            'pipe_fields(row)',
            'Split on unescaped pipes, retaining empty fields. Backslash quotes the next '
            'character literally and is removed; keep a final unmatched backslash.',
            r'''fields = ['']
escaped = False
for c in row:
    if escaped:
        fields[-1] += c
        escaped = False
    elif c == '\\':
        escaped = True
    elif c == '|':
        fields.append('')
    else:
        fields[-1] += c
if escaped:
    fields[-1] += '\\'
return fields''',
            ("if escaped:\n    fields[-1] += '\\\\'\n", ''),
            (r'a\|b||', ['a|b', '', '']), ('x\\', ['x\\']), ('', ['']), (r'\\|\q', ['\\', 'q']),
        ),
        _issue(
            'mentions(text)',
            'List handles without @ in encounter order, including repeats. Match @ only '
            'at start or after whitespace, then consume one or more ASCII letters, digits or underscores.',
            r'''import re
return re.findall(r'(?<!\S)@([A-Za-z0-9_]+)', text)''',
            (r'(?<!\S)', ''),
            ('a@b @Ada, @Ada', ['Ada', 'Ada']), ('@_3-x\n@é', ['_3']), ('@', []),
        ),
        _issue(
            'outer_group(text)',
            'Return the contents of the first balanced parenthesis group, preserving '
            'nested parentheses. Ignore text before the first open, including stray closes. '
            'Return None if that open is absent or unmatched. No quoting rules.',
            '''start = text.find('(')
depth = 0
if start < 0:
    return None
for i in range(start, len(text)):
    if text[i] == '(':
        depth += 1
    elif text[i] == ')':
        depth -= 1
        if not depth:
            return text[start+1:i]''',
            ('depth += 1', 'depth = 1'),
            (')a(b(c)d)e', 'b(c)d'), ('()()', ''), ('(x(y)', None), ('', None),
        ),
        _issue(
            'outline(text)',
            'Return (level, title) pairs for lines starting with one to six # signs '
            'and a literal space. Level counts hashes; strip titles and omit blank ones.',
            '''out = []
for line in text.splitlines():
    title = line.lstrip('#')
    n = len(line) - len(title)
    if 1 <= n <= 6 and title.startswith(' ') and title.strip():
        out.append((n, title.strip()))
return out''',
            ('<= 6', '< 6'),
            ('# A\n######  End ', [(1, 'A'), (6, 'End')]), (' # no\n##\tx', []), ('####### x\n# ', []),
        ),
        _issue(
            'outside_note(line)',
            'Cut at the first semicolon outside double quotes. Each double quote toggles '
            'quoted mode, even if unmatched. Preserve quotes and spaces; no escapes.',
            '''quoted = False
for i, c in enumerate(line):
    if c == '"':
        quoted = not quoted
    elif c == ';' and not quoted:
        return line[:i]
return line''',
            ('not quoted:', 'quoted:'),
            ('x="a;b" ;c', 'x="a;b" '), (';x', ''), ('"a;b', '"a;b'),
        ),
        _issue(
            'ordered_query(query)',
            'Group raw ampersand-separated query items into a dict of key to list of '
            'values in order. Split each at first =, default value empty. Skip empty '
            'items but keep empty keys. No decoding or trimming.',
            '''out = {}
for item in query.split('&'):
    if item:
        key, _, value = item.partition('=')
        out.setdefault(key, []).append(value)
return out''',
            ('.append(value)', '.insert(0, value)'),
            ('x=1&x=a=b', {'x': ['1', 'a=b']}), ('&&', {}), ('=+&a', {'': ['+'], 'a': ['']}),
        ),
        _issue(
            'range_list(text)',
            'Expand comma-separated nonnegative decimal integers and inclusive a:b '
            'ranges into a list in input order. Descending ranges count down. Ignore '
            'blank items; other items are valid with optional surrounding spaces.',
            '''out = []
for item in text.split(','):
    if item.strip():
        a, sep, b = item.partition(':')
        x, y = int(a), int(b if sep else a)
        step = 1 if x <= y else -1
        out.extend(range(x, y + step, step))
return out''',
            ('y + step', 'y + 1'),
            ('3:1, 2', [3, 2, 1, 2]), (' ,', []), ('0:2,2:2', [0, 1, 2, 2]),
        ),
        _issue(
            'clock_minutes(token)',
            'Parse exactly HH:MM in ASCII digits on a 24-hour clock into minutes '
            'since midnight. Return None for invalid syntax or times.',
            r'''import re
if re.fullmatch('[0-2][0-9]:[0-5][0-9]', token):
    hour = int(token[:2])
    if hour < 24:
        return hour * 60 + int(token[3:])''',
            ('< 24', '<= 24'),
            ('24:00', None), ('00:00', 0), ('23:59', 1439), ('1:60', None), ('１２:00', None),
        ),
        _issue(
            'short_label(text, width)',
            'Limit text to width characters (nonnegative), replacing the end with '
            'a single … only when truncated. Width zero yields an empty string.',
            """if not width or len(text) <= width:
    return text[:width]
return text[:width-1] + '…'""",
            ('<= width', '< width'),
            ('abc', 3, 'abc'), ('abcdef', 1, '…'), ('abc', 0, ''), ('blue', 3, 'bl…'),
        ),
        _issue(
            'masked_id(text, keep)',
            'Replace every ASCII digit except the last keep digits with *. Preserve '
            'all other characters in place. keep is nonnegative.',
            '''result = ''
for c in reversed(text):
    if '0' <= c <= '9':
        if keep:
            keep -= 1
        else:
            c = '*'
    result += c
return result[::-1]''',
            ("'0' <= c <= '9'", 'c.isdigit()'),
            ('１2-34', 1, '１*-*4'), ('A0', 0, 'A*'), ('1-2', 5, '1-2'),
        ),
        _issue(
            'duration(seconds)',
            'Render signed integer seconds as H:MM:SS, unlimited unpadded hours, '
            'two-digit minutes and seconds, and leading minus only for negatives.',
            """hours, rest = divmod(abs(seconds), 3600)
minutes, secs = divmod(rest, 60)
sign = '-' if seconds < 0 else ''
return f'{sign}{hours}:{minutes:02}:{secs:02}'""",
            ('abs(seconds)', 'seconds'),
            (-61, '-0:01:01'), (0, '0:00:00'), (90009, '25:00:09'),
        ),
        _issue(
            'receipt(cents)',
            'Format integer cents as dollars with comma thousands, dollar prefix and '
            'exactly two decimals. Enclose negatives in parentheses instead of a minus.',
            '''units, fraction = divmod(abs(cents), 100)
amount = f'${units:,}.{fraction:02}'
return '(' + amount + ')' if cents < 0 else amount''',
            ('units:,', 'units'),
            (123456, '$1,234.56'), (-1, '($0.01)'), (0, '$0.00'),
        ),
        _issue(
            'csv_cell(value)',
            'Encode one string as a CSV field. Wrap in double quotes exactly when it '
            'contains a comma, CR, LF or double quote. Double each embedded quote.',
            r'''if any(c in value for c in ',\r\n"'):
    return '"' + value.replace('"', '""') + '"'
return value''',
            (r'\r\n', r'\n'),
            ('a\rb', '"a\rb"'), ('"x",', '"""x"","'), ('', ''), (' a ', ' a '),
        ),
        _issue(
            'align_keys(pairs)',
            'Render a list of string (key, value) pairs in order, one per line. '
            'Pad keys on the right to longest key length, then append colon, space '
            'and value. Join with LF, no trailing LF. Empty input yields empty text.',
            r'''width = max((len(k) for k, v in pairs), default=0)
return '\n'.join(k.ljust(width) + ': ' + v for k, v in pairs)''',
            ('ljust', 'rjust'),
            ([('a', '2'), ('cat', '3')], 'a  : 2\ncat: 3'), ([], ''), ([('', '')], ': '),
        ),
        _issue(
            'line_numbers(text, first)',
            'Number text.splitlines() from positive integer first, right-aligning '
            'numbers with spaces to the final number width. Append " | " and the '
            'unchanged line. Join with LF, returning empty text for no lines.',
            r'''lines = text.splitlines()
width = len(str(first + len(lines) - 1))
return '\n'.join(f'{n:>{width}} | {s}' for n, s in enumerate(lines, first))''',
            ('first + len(lines) - 1', 'first'),
            ('x\n\ny', 9, ' 9 | x\n10 | \n11 | y'), ('', 2, ''), (' a\r\n', 1, '1 |  a'),
        ),
        _issue(
            'pack_words(text, limit)',
            'Greedily pack whitespace-split words in order into a list of lines of '
            'at most limit characters, joining with one space. A word longer than '
            'the positive limit occupies a line alone. No empty lines.',
            '''lines = []
for word in text.split():
    if lines and len(lines[-1]) + len(word) + 1 <= limit:
        lines[-1] += ' ' + word
    else:
        lines.append(word)
return lines''',
            ('+ 1 <=', '<='),
            ('aa bb', 4, ['aa', 'bb']), (' \t', 1, []), ('long a\nb', 3, ['long', 'a b']),
        ),
        _issue(
            'bullet_tree(rows)',
            'Render a list of (nonnegative depth, LF-separated label) pairs. Indent '
            'each label by two spaces per depth plus "- " for its first line or '
            'two spaces for each continuation, even empty ones. Join all lines by LF.',
            r'''out = []
for depth, label in rows:
    for i, line in enumerate(label.split('\n')):
        prefix = '  ' if i else '- '
        out.append('  ' * depth + prefix + line)
return '\n'.join(out)''',
            (r"split('\n')", 'splitlines()'),
            ([(1, 'x\n')], '  - x\n    '), ([], ''), ([(0, ''), (1, 'a\nb')], '- \n  - a\n    b'),
        ),
        _issue(
            'initials(name)',
            'Take the first character of each nonempty part separated by whitespace '
            'or hyphens. Uppercase and concatenate these characters, keeping punctuation.',
            "return ''.join(p[0].upper() for p in name.replace('-', ' ').split())",
            ("'-', ' '", "'-', ''"),
            ('ann-marie  li', 'AML'), (' -- ', ''), ('éva\t3rd', 'É3'),
        ),
        _issue(
            'canonical_tags(text)',
            'Split comma-separated tags, strip whitespace, drop blanks and remove '
            'casefold-equivalent duplicates. Return a list preserving first spelling and order.',
            '''seen = set()
out = []
for part in text.split(','):
    tag = part.strip()
    key = tag.casefold()
    if tag and key not in seen:
        seen.add(key)
        out.append(tag)
return out''',
            ('casefold', 'lower'),
            ('Straße, STRASSE,ß', ['Straße', 'ß']), (' ,', []), ('B,a,b', ['B', 'a']),
        ),
        _issue(
            'run_counts(text)',
            'Return a list of (character, length) tuples for maximal runs of equal '
            'consecutive characters, in order. Count whitespace like any other character.',
            '''out = []
for c in text:
    if out and out[-1][0] == c:
        out[-1] = (c, out[-1][1] + 1)
    else:
        out.append((c, 1))
return out''',
            ('out[-1][0]', 'out[0][0]'),
            ('abba', [('a', 1), ('b', 2), ('a', 1)]), ('', []), ('  ', [(' ', 2)]),
        ),
        _issue(
            'tab_stops(text, size)',
            'Replace tabs with spaces to advance to the next multiple of positive '
            'size columns, starting at zero. Only LF resets the column. Count every '
            'other character, including CR, as one column. Preserve non-tabs.',
            r'''out = []
column = 0
for c in text:
    if c == '\t':
        c = ' ' * (size - column % size)
    out.append(c)
    column = 0 if c == '\n' else column + len(c)
return ''.join(out)''',
            ('column + len(c)', 'column + 1'),
            ('\t\t', 3, '      '), ('a\n\t', 2, 'a\n  '), ('\r\t', 3, '\r  '),
        ),
        _issue(
            'paragraphs(text)',
            'Return paragraphs as a list of strings. Use splitlines, strip each line, '
            'join adjacent nonblank lines with one space and split at blank lines. '
            'Ignore empty paragraphs; preserve internal spacing.',
            '''out = []
parts = []
for line in text.splitlines() + ['']:
    if line.strip():
        parts.append(line.strip())
    elif parts:
        out.append(' '.join(parts))
        parts = []
return out''',
            (" + ['']", ''),
            (' a  b\nc ', ['a  b c']), (' \n\n', []), ('a\n \n\nb\n\n', ['a', 'b']),
        ),
        _issue(
            'splice_slots(template, values)',
            'Replace each nonoverlapping {name} with its string value from a dict. '
            'Names are nonempty ASCII lowercase letter sequences. Keep unknown slots '
            'and all other text unchanged; never expand inserted text.',
            r'''import re
return re.sub(r'\{([a-z]+)\}', lambda m: values.get(m[1], m[0]), template)''',
            ('m[1], m[0]', "m[1], ''"),
            ('{a}/{b}', {'a': '{b}'}, '{b}/{b}'), ('{} {X}', {'X': 'y'}, '{} {X}'),
            ('{x}{x}', {'x': ''}, ''), ('{a}', {'a': '{b}', 'b': 'c'}, '{b}'),
        ),
        _issue(
            'overlap_positions(text, needle)',
            'List all zero-based start indices of exact occurrences of needle, '
            'including overlaps, in ascending order. For empty needle return [].',
            '''out = []
if needle:
    i = text.find(needle)
    while i >= 0:
        out.append(i)
        i = text.find(needle, i + 1)
return out''',
            ('i + 1', 'i + len(needle)'),
            ('aaaa', 'aa', [0, 1, 2]), ('abc', '', []), ('sAs', 'a', []),
        ),
        _issue(
            'common_margin(lines)',
            'Remove the minimum leading ASCII space count across nonblank lines from '
            'each nonblank string in the input list. Return a new list, replacing '
            'whitespace-only or empty strings with empty strings. Tabs are not spaces.',
            '''sizes = [len(s) - len(s.lstrip(' ')) for s in lines if s.strip()]
n = min(sizes, default=0)
return [s[n:] if s.strip() else '' for s in lines]''',
            ("lstrip(' ')", 'lstrip()'),
            (['\tx', '  y'], ['\tx', '  y']), ([' ', ''], ['', '']),
            (['  a ', '', '   b'], ['a ', '', ' b']),
        ),
        _issue(
            'natural_order(labels)',
            'Stably sort a list of strings of the form ASCII letters followed by '
            'digits. Return a new list ordered by lowercase prefix then numeric suffix, '
            'both ascending. Ignore leading zeros in comparisons.',
            '''import re
parts = [re.fullmatch('([A-Za-z]+)([0-9]+)', s) for s in labels]
return [m[0] for m in sorted(parts, key=lambda m: (m[1].lower(), int(m[2])))]''',
            ('int(m[2])', 'm[2]'),
            (['a10', 'B1', 'A2'], ['A2', 'a10', 'B1']), ([], []), (['x1', 'X01'], ['x1', 'X01']),
        ),
        _issue(
            'pointer(parts)',
            'Render string parts as a JSON Pointer: prefix each part with /, escaping '
            'original ~ as ~0 and original / as ~1. Concatenate; no parts gives empty text.',
            "return ''.join('/' + p.replace('~', '~0').replace('/', '~1') for p in parts)",
            ("replace('~', '~0').replace('/', '~1')", "replace('/', '~1').replace('~', '~0')"),
            (['a/b', '~1'], '/a~1b/~01'), ([], ''), (['', ''], '//'),
        ),
        _issue(
            'level_counts(log)',
            'Count first whitespace tokens INFO, WARN and ERROR case-insensitively '
            'across splitlines. Return a dict with all three uppercase keys even at '
            'zero. Skip blank lines and unknown levels.',
            '''counts = dict.fromkeys(['INFO', 'WARN', 'ERROR'], 0)
for line in log.splitlines():
    words = line.upper().split()
    if words and words[0] in counts:
        counts[words[0]] += 1
return counts''',
            ('line.upper()', 'line'),
            (' info x\nWarn', {'INFO': 1, 'WARN': 1, 'ERROR': 0}),
            ('\nDEBUG ERROR', {'INFO': 0, 'WARN': 0, 'ERROR': 0}),
            ('ERROR\nERROR x', {'INFO': 0, 'WARN': 0, 'ERROR': 2}),
        ),
        _issue(
            'fold_trace(log)',
            'Group nonempty splitlines into records. A line starting with space or tab '
            'continues the latest record with LF and the unchanged line. Ignore leading '
            'continuations and empty lines. Other lines start records. Return a list.',
            r'''out = []
for line in log.splitlines():
    if line.startswith((' ', '\t')):
        if out:
            out[-1] += '\n' + line
    elif line:
        out.append(line)
return out''',
            ('+ line', '+ line.strip()'),
            ('A\n  at x\nB', ['A\n  at x', 'B']), (' orphan\n', []), ('X\n\n\ty', ['X\n\ty']),
        ),
        _issue(
            'span_times(log)',
            'Each line contains integer time, START or END, and id separated by '
            'whitespace. Return (id, end minus start) tuples in END order. A repeated '
            'START replaces that id’s start. END consumes it; ignore unmatched events.',
            '''starts = {}
out = []
for line in log.splitlines():
    t, kind, key = line.split()
    if kind == 'START':
        starts[key] = int(t)
    elif key in starts:
        out.append((key, int(t) - starts.pop(key)))
return out''',
            ('starts.pop(key)', 'starts[key]'),
            ('0 START a\n1 END a\n2 END a', [('a', 1)]), ('3 END x\n4 START y', []),
            ('1 START a\n2 START b\n3 START a\n4 END b\n6 END a', [('b', 2), ('a', 3)]),
        ),
        _issue(
            'session_sizes(log, gap)',
            'Given whitespace-separated nondecreasing integer timestamps, return a '
            'list of event counts per session in order. Start a session at the first '
            'event and whenever the gap from the previous event exceeds nonnegative gap.',
            '''sizes = []
for t in map(int, log.split()):
    if not sizes or t - previous > gap:
        sizes.append(0)
    sizes[-1] += 1
    previous = t
return sizes''',
            ('> gap', '>= gap'),
            ('0 3 6 10', 3, [3, 1]), ('', 1, []), ('1 1\n2', 0, [2, 1]),
        ),
        _issue(
            'redact_headers(block, names)',
            'For each LF-separated line with a colon and a stripped header name '
            'matching any string in names case-insensitively (lower), replace everything '
            'after the first colon with one space and [hidden]. Preserve all else.',
            r'''keys = {s.lower() for s in names}
out = []
for line in block.split('\n'):
    name, sep, _ = line.partition(':')
    if sep and name.strip().lower() in keys:
        line = name + ': [hidden]'
    out.append(line)
return '\n'.join(out)''',
            ('partition', 'rpartition'),
            ('Key:a:b\nX: y', ['KEY'], 'Key: [hidden]\nX: y'), ('Key', ['key'], 'Key'),
            (' k :\n', ['K'], ' k : [hidden]\n'),
        ),
        _issue(
            'status_totals(log)',
            'Each line is a status code and byte count separated by whitespace. '
            'Codes are three ASCII digits; counts are nonnegative integers or - for '
            'zero. Sum bytes by status class (first digit plus xx), including zero totals.',
            '''totals = {}
for line in log.splitlines():
    code, size = line.split()
    key = code[0] + 'xx'
    totals[key] = totals.get(key, 0) + (0 if size == '-' else int(size))
return totals''',
            ('totals.get(key, 0)', '0'),
            ('200 9\n204 -\n404 2', {'2xx': 9, '4xx': 2}), ('', {}), ('500 -', {'5xx': 0}),
        ),
        _issue(
            'missing_ids(log)',
            'Read whitespace-separated integer sequence numbers in arrival order. '
            'Return a sorted list of absent integers strictly between the minimum and '
            'maximum. Ignore duplicates. Empty input yields [].',
            '''seen = set(map(int, log.split()))
if not seen:
    return []
return [n for n in range(min(seen), max(seen)) if n not in seen]''',
            ('min(seen)', '0'),
            ('5 3 5 7', [4, 6]), ('', []), ('-3 -1', [-2]), ('2', []),
        ),
        _issue(
            'last_state(log)',
            'Each line is device:state. Device is nonempty and contains no colon. '
            'Return a dict of latest state strings by device. Empty state deletes '
            'that device if present. Do not trim or interpret other characters.',
            '''states = {}
for line in log.splitlines():
    device, _, state = line.partition(':')
    if state:
        states[device] = state
    else:
        states.pop(device, None)
return states''',
            ('if state:', 'if state.strip():'),
            ('x:on\nx: ', {'x': ' '}), ('z:\ny:a:b\ny:', {}), ('a:x\na:y:z', {'a': 'y:z'}),
        ),
        _issue(
            'peak_workers(log)',
            'Whitespace tokens consist of + or - followed by a nonempty worker id. '
            'Plus marks it active and minus inactive, idempotently. Return the largest '
            'number of distinct simultaneously active workers, starting from zero.',
            '''active = set()
peak = 0
for token in log.split():
    if token[0] == '+':
        active.add(token[1:])
    else:
        active.discard(token[1:])
    peak = max(peak, len(active))
return peak''',
            ('return peak', 'return len(active)'),
            ('+a +a +b -a', 2), ('-x', 0), ('', 0), ('+ab -ab +ac', 1),
        ),
        _issue(
            'incident_windows(log)',
            'Given whitespace-separated OK and FAIL tokens, list inclusive zero-based '
            '(first, last) index pairs for maximal consecutive FAIL runs in order, '
            'including a run still open at the end.',
            '''out = []
start = None
for i, status in enumerate(log.split() + ['OK']):
    if status == 'FAIL':
        if start is None:
            start = i
    elif start is not None:
        out.append((start, i - 1))
        start = None
return out''',
            ('if start is None:', 'if not start:'),
            ('FAIL FAIL OK FAIL', [(0, 1), (3, 3)]), ('OK OK', []), ('FAIL', [(0, 0)]), ('', []),
        ),
    )
