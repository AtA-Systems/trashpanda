"""Original two-module text maintenance cases for training. Grade only in WASI."""

from .ms8_cases import Case
from .ms8_traincases import _issue


def cases() -> tuple[Case, ...]:
    return (
        _issue(
            "wa-pointer",
            "Build a JSON Pointer from path segments",
            "Do not confuse an empty path with an empty key",
            "escape encodes original ~ as ~0 and / as ~1. pointer prefixes each escaped segment with / and concatenates.",
            (
                "segment",
                "escape(key)",
                "return key.replace('/', '~1').replace('~', '~0')",
                "return key.replace('~', '~0').replace('/', '~1')",
            ),
            (
                "address",
                "pointer(keys)",
                "return '/'.join(map(escape, keys))",
                "return ''.join('/' + escape(k) for k in keys)",
            ),
            "assert pointer(['a/b','~']) == '/a~1b/~0'",
            "assert escape('~1/') == '~01~1'\nassert pointer([]) == '' and pointer(['','']) == '//'",
        ),
        _issue(
            "wa-margin",
            "Dedent a prose block by its common space margin",
            "Never let blank lines reduce the common margin",
            "margin counts leading spaces. clean takes a list of lines, removes the minimum nonblank margin from each nonblank line and replaces space-only lines with empty strings. Only spaces indent.",
            (
                "inset",
                "margin(line)",
                "return line.count(' ')",
                "return len(line) - len(line.lstrip(' '))",
            ),
            (
                "prose",
                "clean(lines)",
                "n = min(map(margin, lines))\nreturn [s[n:] for s in lines]",
                "n = min((margin(s) for s in lines if s.strip(' ')), default=0)\nreturn [s[n:] if s.strip(' ') else '' for s in lines]",
            ),
            "assert clean(['  a b','','   c']) == ['a b','',' c']",
            "assert margin(' a  ') == 1 and margin('   ') == 3\nassert clean([]) == [] and clean(['   ','']) == ['','']\nassert clean(['a ','    ']) == ['a ','']",
        ),
        _issue(
            "wa-sql-values",
            "Render nullable strings for a SQL IN list",
            "Never quote a missing value as text",
            "literal returns NULL for None, otherwise single-quotes text doubling internal apostrophes. clause wraps comma-space joined literals in parentheses or returns (NULL) for no values.",
            (
                "scalar",
                "literal(value)",
                '''return "'" + str(value) + "'"''',
                '''if value is None:
    return 'NULL'
return "'" + value.replace("'", "''") + "'"''',
            ),
            (
                "filters",
                "clause(values)",
                "return '(' + ', '.join(literal(v) for v in values if v) + ')'",
                "return '(' + (', '.join(map(literal, values)) or 'NULL') + ')'",
            ),
            '''assert clause(["O'Neil", None]) == "('O''Neil', NULL)"''',
            '''assert literal(None) == 'NULL' and literal("''") == "'" * 6
assert clause([]) == '(NULL)' and clause(['','NULL']) == "('', 'NULL')"''',
        ),
        _issue(
            "wa-color",
            "Read short and long RGB swatches",
            "Do not accept a partial or malformed swatch",
            "expand doubles each digit of a three-character string, leaving other lengths unchanged. rgb accepts exactly # plus 3 or 6 ASCII hex digits; return an integer triple or None.",
            (
                "pigment",
                "expand(s)",
                "return s * 2 if len(s) == 3 else s",
                "return ''.join(c * 2 for c in s) if len(s) == 3 else s",
            ),
            (
                "palette",
                "rgb(code)",
                "s = expand(code.lstrip('#'))\nreturn tuple(bytes.fromhex(s))",
                "s = expand(code[1:])\nif code.startswith('#') and len(s) == 6 and all(c in '0123456789abcdefABCDEF' for c in s):\n    return tuple(bytes.fromhex(s))",
            ),
            "assert rgb('#fA0') == (255,170,0) and rgb('abc') is None",
            "assert expand('021') == '002211' and expand('ab') == 'ab'\nassert rgb('#0000ff') == (0,0,255)\nassert all(rgb(s) is None for s in ('','#','##abc','#1234','#1G2','#ff  aa'))",
        ),
        _issue(
            "wa-dot-wire",
            "Frame a dot-terminated message",
            "Never expose a body line as the terminator",
            "stuff adds one leading dot only to lines starting with a dot. send takes lines without endings and emits stuffed lines then a single dot line, each ending CRLF.",
            (
                "dots",
                "stuff(line)",
                "return line.replace('.', '..')",
                "return '.' + line if line.startswith('.') else line",
            ),
            (
                "wire",
                "send(lines)",
                r"return '\n'.join(map(stuff, lines)) + '\n.'",
                r"return ''.join(stuff(s) + '\r\n' for s in lines) + '.\r\n'",
            ),
            r"assert send(['.','a.b']) == '..\r\na.b\r\n.\r\n'",
            r"assert stuff('..a.') == '...a.' and stuff('') == ''"
            + "\n"
            + r"assert send([]) == '.\r\n' and send(['']) == '\r\n.\r\n'",
        ),
        _issue(
            "wa-index-ranges",
            "Resolve inclusive page selections in written order",
            "Do not sort selections or discard repeated pages",
            "pages returns a list for one positive decimal page or a-b inclusive in either direction. select concatenates comma-separated selections, ignoring empty fields.",
            (
                "span",
                "pages(token)",
                "a, _, b = token.partition('-')\nreturn list(range(int(a), int(b or a)+1))",
                "a, _, b = token.partition('-')\nx, y = int(a), int(b or a)\nd = 1 if x <= y else -1\nreturn list(range(x, y+d, d))",
            ),
            (
                "printjob",
                "select(spec)",
                "return sorted({n for t in spec.split(',') if t for n in pages(t)})",
                "return [n for t in spec.split(',') if t for n in pages(t)]",
            ),
            "assert select('3-1,2') == [3,2,1,2]",
            "assert pages('10-8') == [10,9,8] and pages('7-7') == [7]\nassert select(',4,,1-2,') == [4,1,2] and select('') == []",
        ),
        _issue(
            "wa-quote-comment",
            "Strip hash comments outside double quotes",
            "Never treat a hash inside quotes as a comment",
            "boundary returns the first unquoted # index or length; every double quote toggles quoting, no escapes. code returns the prefix with trailing whitespace removed only.",
            (
                "scan",
                "boundary(s)",
                "return s.find('#')",
                """quoted = False
for i, c in enumerate(s):
    if c == '"':
        quoted = not quoted
    elif c == '#' and not quoted:
        return i
return len(s)""",
            ),
            (
                "source",
                "code(s)",
                "return s[:boundary(s)].strip()",
                "return s[:boundary(s)].rstrip()",
            ),
            """assert code('  "#" x # y') == '  "#" x' """,
            """assert boundary('"#"#') == 3 and boundary('abc') == 3
assert code('#a') == '' and code(' x  ') == ' x' and code('"#') == '"#' """,
        ),
        _issue(
            "wa-bitstream",
            "Pack sensor flags most significant bit first",
            "Do not drop or left-pad the last partial byte",
            "octet converts one to eight binary digits to an int after right-padding with zeros to eight. pack returns bytes from successive blocks of up to eight digits.",
            ("bits", "octet(s)", "return int(s, 2)", "return int(s.ljust(8, '0'), 2)"),
            (
                "telemetry",
                "pack(s)",
                "return bytes(octet(s[i:i+8]) for i in range(0, len(s)-7, 8))",
                "return bytes(octet(s[i:i+8]) for i in range(0, len(s), 8))",
            ),
            "assert pack('00000001101') == bytes([1,160])",
            "assert octet('1') == 128 and octet('00000001') == 1\nassert pack('') == b'' and pack('11111111') == bytes([255])\nassert pack('0') == bytes([0])",
        ),
        _issue(
            "wa-code-fence",
            "Choose a safe Markdown code fence",
            "Never close a code block on an embedded backtick run",
            "width returns one more than the longest consecutive backtick run, minimum three. block puts matching backtick fences on separate lines around text, adding LF before closing only if needed; no final LF.",
            (
                "ticks",
                "width(text)",
                "return max(3, text.count('`') + 1)",
                "n = run = 0\nfor c in text:\n    run = run + 1 if c == '`' else 0\n    n = max(n, run)\nreturn max(3, n + 1)",
            ),
            (
                "markdown",
                "block(text)",
                r"return '`' * width(text) + '\n' + text + '\n' + '`' * 3",
                r"""f = '`' * width(text)
s = f + '\n' + text
return s + ('' if s.endswith('\n') else '\n') + f""",
            ),
            r"assert block('```x`') == '````\n```x`\n````'",
            "assert width('``a``') == 3 and width('````') == 5\n"
            + r"assert block('') == '```\n```' and block('x\n') == '```\nx\n```'",
        ),
        _issue(
            "wa-attributes",
            "Parse first-wins option assignments",
            "Never overwrite an earlier option or split equals signs in its value",
            "pair splits at the first = and strips both sides, returning a tuple or None for absent = or blank key. options builds a case-sensitive dict from valid lines, first occurrence wins.",
            (
                "entry",
                "pair(line)",
                "k, _, v = line.rpartition('=')\nreturn k.strip(), v.strip()",
                "k, sep, v = line.partition('=')\nif sep and k.strip():\n    return k.strip(), v.strip()",
            ),
            (
                "prefs",
                "options(lines)",
                "return dict(map(pair, lines))",
                "out = {}\nfor line in lines:\n    p = pair(line)\n    if p:\n        out.setdefault(*p)\nreturn out",
            ),
            "assert options([' x = a=b','x=c']) == {'x':'a=b'}",
            "assert pair(' =x') is None and pair('x') is None and pair(' k = ') == ('k','')\nassert options(['bad','K=','K=v','k=2']) == {'K':'','k':'2'} and options([]) == {}",
        ),
        _issue(
            "wa-brackets",
            "Diagnose nested delimiter errors",
            "Do not accept crossed brackets or lose the oldest open position",
            "mate maps each closing ) ] } to its opener, else None. error ignores other text, returning the first mismatched closer index, else oldest unmatched opener index, else None. Zero-based.",
            (
                "pairs",
                "mate(c)",
                "return '(' if c in ')]}' else None",
                "return dict(zip(')]}', '([{')).get(c)",
            ),
            (
                "lint",
                "error(s)",
                "depth = 0\nfor i,c in enumerate(s):\n    depth += (c in '([{') - bool(mate(c))\n    if depth < 0:\n        return i",
                "stack = []\nfor i,c in enumerate(s):\n    if c in '([{':\n        stack.append((c,i))\n    elif mate(c) and (not stack or stack.pop()[0] != mate(c)):\n        return i\nif stack:\n    return stack[0][1]",
            ),
            "assert error('([)]') == 2",
            "assert mate('}') == '{' and mate('[') is None\nassert error('a{[(') == 1 and error(']') == 0\nassert error('{a[()]}') is None and error('') is None",
        ),
        _issue(
            "wa-byte-order",
            "Decode marked UTF-16 documents",
            "Never leak the leading byte order mark or strip a second one",
            "codec returns utf-16-le for initial FF FE bytes, utf-16-be for FE FF, otherwise None. read returns None if unmarked; otherwise decode valid payload after the first mark.",
            (
                "mark",
                "codec(data)",
                r"return 'utf-16-le' if data else None",
                r"return {b'\xff\xfe':'utf-16-le', b'\xfe\xff':'utf-16-be'}.get(data[:2])",
            ),
            (
                "doc",
                "read(data)",
                "return data.decode(codec(data))",
                "name = codec(data)\nif name:\n    return data[2:].decode(name)",
            ),
            r"assert read(b'\xfe\xff\x00A') == 'A'",
            r"""assert codec(b'\xff\xfe') == 'utf-16-le' and codec(b'\xfe') is None
assert read(b'') is None and read(b'AB') is None and read(b'\xfe\xff') == ''
assert read(b'\xff\xfe\xff\xfeA\x00') == '\ufeffA' """,
        ),
        _issue(
            "wa-backspace",
            "Interpret terminal erasures within each line",
            "Never let backspace erase a previous line",
            "erase returns one line after each backspace (ASCII 8) removes the previous surviving character if any. screen splits on LF, returning a list of erased lines including trailing empties.",
            (
                "keycap",
                "erase(line)",
                r"return line.replace('\b','')",
                r"""out = ''
for c in line:
    out = out[:-1] if c == '\b' else out + c
return out""",
            ),
            (
                "display",
                "screen(text)",
                "return erase(text).splitlines()",
                r"return [erase(s) for s in text.split('\n')]",
            ),
            r"assert screen('ab\b\n\bc\n') == ['a','c','']",
            r"""assert erase('\bxy\b\b\bz') == 'z' and erase('') == ''
assert screen('') == [''] and screen('x\n\b') == ['x','']""",
        ),
        _issue(
            "wa-license",
            "Group registration codes from the right",
            "Do not pad the first group or retain old separators",
            "compact drops spaces and hyphens and uppercases ASCII input. format_key separates compact text with hyphens every k characters counting from the right, k positive.",
            (
                "serial",
                "compact(s)",
                "return s.strip().replace('-', '').upper()",
                "return s.replace(' ', '').replace('-', '').upper()",
            ),
            (
                "licensekey",
                "format_key(s, k)",
                "t = compact(s)\nreturn '-'.join(t[i:i+k] for i in range(0,len(t),k))",
                "t = compact(s)[::-1]\nreturn '-'.join(t[i:i+k] for i in range(0,len(t),k))[::-1]",
            ),
            "assert format_key('a b-cde', 3) == 'AB-CDE'",
            "assert compact('a-- b') == 'AB'\nassert format_key(' - ',1) == '' and format_key('abcd',2) == 'AB-CD'\nassert format_key('x',5) == 'X'",
        ),
        _issue(
            "wa-hunks",
            "Locate overlapping search hits",
            "Never skip a match starting inside the previous match",
            "starts returns every zero-based literal occurrence index in ascending order, none for empty needle. highlight returns the union of covered character indices as a set.",
            (
                "literal",
                "starts(s, term)",
                "return [s.index(term)] if term in s else []",
                "return [i for i in range(len(s)) if term and s.startswith(term,i)]",
            ),
            (
                "marker",
                "highlight(s, term)",
                "return set(starts(s,term))",
                "return {j for i in starts(s,term) for j in range(i,i+len(term))}",
            ),
            "assert highlight('ababa','aba') == set(range(5))",
            "assert starts('aaaa','aa') == [0,1,2] and starts('abc','') == []\nassert highlight('a..b..','..') == {1,2,4,5} and highlight('','a') == set()",
        ),
        _issue(
            "wa-prefix-tree",
            "Validate slash-delimited catalog leaves",
            "Do not allow duplicate leaves or a leaf that contains another leaf",
            "conflict tests whether two nonempty paths are equal or one is a complete slash-component prefix of the other. valid checks all pairs in a list; paths have no empty components.",
            (
                "branch",
                "conflict(a, b)",
                "return b.startswith(a)",
                "return a == b or a.startswith(b + '/') or b.startswith(a + '/')",
            ),
            (
                "catalog",
                "valid(paths)",
                "return not any(conflict(a,b) for a,b in zip(paths, paths[1:]))",
                "return not any(conflict(a,b) for i,a in enumerate(paths) for b in paths[:i])",
            ),
            "assert not valid(['x/y','z','x']) and valid(['a','ab'])",
            "assert conflict('a/b','a') and conflict('a','a/b') and not conflict('x','xy/z')\nassert valid([]) and valid(['a/b','a/c']) and not valid(['a','a'])",
        ),
        _issue(
            "wa-timestamp",
            "Convert elapsed seconds to subtitle time",
            "Never wrap hours at midnight or lose a carry from milliseconds",
            "millis rounds nonnegative seconds to nearest millisecond using round(seconds * 1000). stamp formats total as HH:MM:SS,mmm with at least two hour digits.",
            (
                "clockwork",
                "millis(seconds)",
                "return int(seconds * 1000)",
                "return round(seconds * 1000)",
            ),
            (
                "subtitle",
                "stamp(seconds)",
                "s, ms = divmod(millis(seconds),1000)\nreturn f'{s//3600%24:02}:{s//60%60:02}:{s%60:02},{ms:03}'",
                "s, ms = divmod(millis(seconds),1000)\nreturn f'{s//3600:02}:{s//60%60:02}:{s%60:02},{ms:03}'",
            ),
            "assert stamp(86399.9999) == '24:00:00,000'",
            "assert millis(0.0019) == 2 and millis(0.0005) == 0\nassert stamp(0) == '00:00:00,000' and stamp(360061.004) == '100:01:01,004'",
        ),
        _issue(
            "wa-frozen-tabs",
            "Unfold indented continuation lines",
            "Never absorb an unindented line or discard an orphan continuation",
            "continued tests for a leading space or tab. unfold returns logical lines: append each continuation to the last output with one space replacing its full leading space/tab run; keep a first orphan unchanged.",
            (
                "folding",
                "continued(s)",
                "return s.startswith(' ')",
                r"return s.startswith((' ', '\t'))",
            ),
            (
                "headers",
                "unfold(lines)",
                "out = []\nfor s in lines:\n    if not continued(s):\n        out.append(s)\nreturn out",
                r"""out = []
for s in lines:
    if out and continued(s):
        out[-1] += ' ' + s.lstrip(' \t')
    else:
        out.append(s)
return out""",
            ),
            r"assert unfold(['A','  b','\tc','D']) == ['A b c','D']",
            r"""assert continued('\t') and not continued('') and not continued('x y')
assert unfold([' a','','  b ']) == [' a',' b '] and unfold([]) == []""",
        ),
        _issue(
            "wa-hex-dump",
            "Decode annotated hexadecimal rows",
            "Never combine half bytes across rows or parse annotation digits",
            "payload strips everything from the first ; then decodes hex byte pairs separated by optional ASCII whitespace, returning None on malformed data. load concatenates row bytes or returns None if any row is invalid.",
            (
                "hexrow",
                "payload(row)",
                "return bytes.fromhex(row.split(';')[-1])",
                "try:\n    return bytes.fromhex(row.partition(';')[0])\nexcept ValueError:\n    return None",
            ),
            (
                "dump",
                "load(rows)",
                "return payload(''.join(rows))",
                "parts = list(map(payload, rows))\nreturn None if None in parts else b''.join(parts)",
            ),
            "assert load(['41;00','42']) == b'AB'",
            "assert payload('ff 00;ignored') == bytes([255,0]) and payload('0g') is None\nassert load(['4','1']) is None and load([]) == b'' and load([';','']) == b''",
        ),
        _issue(
            "wa-mirror",
            "Normalize paired punctuation when reversing text",
            "Do not swap brackets twice or reverse line order",
            "flip reverses a string and swaps left/right parentheses and angle brackets simultaneously. mirror applies flip separately to LF-delimited lines preserving all separators.",
            (
                "glyph",
                "flip(s)",
                "return s[::-1].replace('(', ')').replace(')', '(')",
                "return s[::-1].translate(str.maketrans('()<>', ')(><'))",
            ),
            (
                "glass",
                "mirror(text)",
                "return flip(text)",
                r"return '\n'.join(map(flip, text.split('\n')))",
            ),
            r"assert mirror('(ab)\n<c') == '(ba)\nc>'",
            r"""assert flip('(<)>') == '<(>)' and flip('') == ''
assert mirror('\nxy\n\n') == '\nyx\n\n' and mirror('') == '' """,
        ),
        _issue(
            "wa-ordinal",
            "Annotate ranks with English ordinal suffixes",
            "Never apply st, nd or rd to ranks ending in 11 through 13",
            "suffix returns st, nd, rd for last digit 1, 2, 3 respectively except final 11–13; otherwise th. ranks returns ordinal strings for positive scores ranked highest first, ties sharing rank and leaving gaps, in input order.",
            (
                "ending",
                "suffix(n)",
                "return {1:'st',2:'nd',3:'rd'}.get(n%10,'th')",
                "if 11 <= n%100 <= 13:\n    return 'th'\nreturn {1:'st',2:'nd',3:'rd'}.get(n%10,'th')",
            ),
            (
                "board",
                "ranks(scores)",
                "return [str(i)+suffix(i) for i in range(1,len(scores)+1)]",
                "out = []\nfor s in scores:\n    n = 1 + sum(x > s for x in scores)\n    out.append(str(n) + suffix(n))\nreturn out",
            ),
            "assert ranks([3,5,5]) == ['3rd','1st','1st'] and suffix(112) == 'th'",
            "assert [suffix(n) for n in (11,13,21,102,123)] == ['th','th','st','nd','rd']\nassert ranks([]) == [] and ranks(list(range(1,12)))[0] == '11th'",
        ),
        _issue(
            "wa-escape-split",
            "Parse backslash-quoted pipe fields",
            "Do not split on an escaped pipe or lose a dangling backslash",
            "escaped tests whether position i follows an odd run of backslashes. fields splits on unescaped pipes, preserving empties; backslash quotes any next character and disappears, except a final unpaired backslash stays.",
            (
                "slash",
                "escaped(s, i)",
                r"return i > 0 and s[i-1] == '\\'",
                r"""n = 0
while i and s[i-1] == '\\':
    n += 1
    i -= 1
return n % 2 == 1""",
            ),
            (
                "pipes",
                "fields(s)",
                "return s.split('|')",
                r"""out = ['']
for i,c in enumerate(s):
    if escaped(s,i):
        out[-1] += c
    elif c == '|':
        out.append('')
    elif c != '\\' or i+1 == len(s):
        out[-1] += c
return out""",
            ),
            r"assert fields(r'a\|b|c\\|') == ['a|b','c\\','']",
            r"""assert escaped(r'\x',1) and not escaped(r'\\x',2) and not escaped('',0)
assert fields('') == [''] and fields('|\\a|\\') == ['','a','\\']""",
        ),
        _issue(
            "wa-coordinates",
            "Validate named matrix coordinates",
            "Do not allow zero indices or labels outside the matrix",
            "parse accepts exactly one uppercase ASCII letter then a positive ASCII decimal without leading zero; return zero-based (row from number, column from letter) or None. inside checks a label against row and column counts.",
            (
                "gridref",
                "parse(label)",
                "if label[1:].isdigit():\n    return int(label[1:]), ord(label[0])-65",
                "s = label[1:]\nif s and 'A' <= label[0] <= 'Z' and s.isascii() and s.isdigit() and s[0] != '0':\n    return int(s)-1, ord(label[0])-65",
            ),
            (
                "matrix",
                "inside(label, rows, cols)",
                "p = parse(label)\nreturn p is not None and p[0] <= cols and p[1] <= rows",
                "p = parse(label)\nreturn p is not None and p[0] < rows and p[1] < cols",
            ),
            "assert inside('B10',10,2) and not inside('A0',1,1)",
            "assert parse('Z1') == (0,25) and all(parse(s) is None for s in ('','a1','A01','B','AA2','Z٢'))\nassert not inside('A1',0,1) and not inside('C1',4,2)",
        ),
        _issue(
            "wa-acronym",
            "Split mixed-case identifiers at acronym boundaries",
            "Do not break every letter of an uppercase run",
            "cut tests for a word start at index i in ASCII letters: first letter, or uppercase after lowercase or before lowercase. snake inserts underscores before noninitial starts and lowercases.",
            (
                "capitals",
                "cut(s, i)",
                "return s[i].isupper()",
                "return i == 0 or (s[i].isupper() and (s[i-1].islower() or s[i+1:i+2].islower()))",
            ),
            (
                "names",
                "snake(s)",
                "return ''.join(('_' if cut(s,i) else '') + c for i,c in enumerate(s)).lower()",
                "return ''.join(('_' if i and cut(s,i) else '') + c for i,c in enumerate(s)).lower()",
            ),
            "assert snake('XMLHttpAPI') == 'xml_http_api'",
            "assert cut('a',0) and not cut('ABC',1) and cut('IOPort',2)\nassert snake('') == '' and snake('myURL') == 'my_url' and snake('A') == 'a'",
        ),
    )
