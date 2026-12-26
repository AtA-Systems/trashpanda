"""Held-out maintenance issues in fixed order. Run guest code only via WASI."""

from .ms8_cases import Case
from .ms8_traincases import _issue


def cases() -> tuple[Case, ...]:
    return (
        _issue(
            "log-runs",
            "Compress adjacent identical log entries into bounded runs",
            "Never merge separated log entries or overflow a run count",
            "split_run returns (message, count) pairs for one run of n >= 0 copies, "
            "filling each pair to positive cap before starting another. encode returns "
            "a flat list of these pairs in log order. Messages are arbitrary strings.",
            (
                "runpack",
                "split_run(message, n, cap)",
                "return [(message, min(n, cap))]",
                "return [(message, min(cap, n-i)) for i in range(0, n, cap)]",
            ),
            (
                "logpack",
                "encode(messages, cap)",
                "return [p for m in dict.fromkeys(messages) for p in split_run(m, messages.count(m), cap)]",
                "from itertools import groupby\nreturn [p for m, g in groupby(messages) for p in split_run(m, len(list(g)), cap)]",
            ),
            "assert encode(['a','a','a','b','a'], 2) == [('a',2),('a',1),('b',1),('a',1)]",
            "assert split_run('x', 0, 3) == [] and split_run('x', 4, 2) == [('x',2)]*2\n"
            "assert encode([], 1) == []\nassert encode(['','', 'y'], 1) == [('',1),('',1),('y',1)]",
        ),
        _issue(
            "console-tabs",
            "Align diagnostic tabs to column stops on each line",
            "Do not carry tab offsets across line breaks or leave a tab at its current stop",
            "gap returns spaces needed from a zero-based column to the next strictly "
            "greater multiple of positive width, as an integer. expand replaces tabs "
            "with that many spaces, resetting column on LF. Other characters each cost one column.",
            (
                "tabstop",
                "gap(column, width)",
                "return -column % width",
                "return width - column % width",
            ),
            (
                "diagnostic",
                "expand(text, width)",
                "return ''.join(' ' * gap(i, width) if c == '\\t' else c for i,c in enumerate(text))",
                "out = []\ncol = 0\nfor c in text:\n    piece = ' ' * gap(col, width) if c == '\\t' else c\n    out.append(piece)\n    col = 0 if c == '\\n' else col + len(piece)\nreturn ''.join(out)",
            ),
            "assert expand('a\\t\\tb', 3) == 'a     b'",
            "assert gap(8, 4) == 4 and gap(11, 4) == 1\n"
            "assert expand('\\tX\\n\\nxy\\t\\n', 2) == '  X\\n\\nxy  \\n'\nassert expand('', 1) == ''",
        ),
        _issue(
            "workspace-path",
            "Resolve workspace navigation against the current directory",
            "Never navigate above the workspace root or prepend the current directory to an absolute path",
            "step mutates a list of directory names for one component: ignore empty and '.', "
            "pop if possible for '..', append otherwise. resolve takes a canonical absolute cwd "
            "string and slash-separated path, returning an absolute string with only root ending in '/'.",
            (
                "crumbs",
                "step(parts, component)",
                "if component:\n    parts.append(component)",
                "if component == '..':\n    if parts:\n        parts.pop()\nelif component not in ('', '.'):\n    parts.append(component)",
            ),
            (
                "navigator",
                "resolve(cwd, path)",
                "parts = cwd.split('/')[1:]\nfor c in path.split('/'):\n    step(parts, c)\nreturn '/' + '/'.join(parts)",
                "parts = [] if path.startswith('/') or cwd == '/' else cwd.split('/')[1:]\nfor c in path.split('/'):\n    step(parts, c)\nreturn '/' + '/'.join(parts)",
            ),
            "assert resolve('/src/lib', '/tmp/../out') == '/out'",
            "p = []\nstep(p, '..')\nstep(p, '.git')\nstep(p, '.')\nassert p == ['.git']\n"
            "assert resolve('/', 'a//b/') == '/a/b' and resolve('/a', '') == '/a'\n"
            "assert resolve('/a/b', '../../../') == '/' and resolve('/a', '../...') == '/...'",
        ),
        _issue(
            "sheet-range",
            "Generate spreadsheet headers across alphabet boundaries",
            "Do not skip the last column or treat A as a zero digit",
            "label converts a positive column number to uppercase spreadsheet notation "
            "(1=A, 26=Z, 27=AA). headers returns an inclusive list from first to last, "
            "in descending order if first is larger.",
            (
                "sheetcol",
                "label(number)",
                "return chr(65 + (number - 1) % 26)",
                "name = ''\nwhile number:\n    number, digit = divmod(number - 1, 26)\n    name = chr(65 + digit) + name\nreturn name",
            ),
            (
                "sheetview",
                "headers(first, last)",
                "return [label(i) for i in range(first, last)]",
                "step = 1 if first <= last else -1\nreturn [label(i) for i in range(first, last + step, step)]",
            ),
            "assert headers(26, 28) == ['Z', 'AA', 'AB']",
            "assert label(52) == 'AZ' and label(16384) == 'XFD'\n"
            "assert headers(704, 702) == ['AAB','AAA','ZZ'] and headers(1, 1) == ['A']",
        ),
        _issue(
            "tile-recency",
            "Refresh tile recency on every access",
            "Never evict a recently reused tile ahead of an older one",
            "touch mutates a unique oldest-first list, making tile newest and dropping "
            "the oldest on overflow, returning True on a hit and False on a miss. "
            "Capacity is nonnegative and initially respected. misses starts empty and "
            "returns missed tile IDs in request order, including repeated misses.",
            (
                "tilecache",
                "touch(cache, tile, capacity)",
                "if tile in cache:\n    return True\ncache.append(tile)\nif len(cache) > capacity:\n    cache.pop(0)\nreturn False",
                "hit = tile in cache\nif hit:\n    cache.remove(tile)\ncache.append(tile)\nif len(cache) > capacity:\n    cache.pop(0)\nreturn hit",
            ),
            (
                "mapview",
                "misses(requests, capacity)",
                "cache = []\nreturn [t for t in dict.fromkeys(requests) if not touch(cache, t, capacity)]",
                "cache = []\nreturn [t for t in requests if not touch(cache, t, capacity)]",
            ),
            "assert misses([1,2,1,3,2], 2) == [1,2,3,2]",
            "c = [0,1]\nassert touch(c, 0, 2) is True and c == [1,0]\n"
            "assert touch(c, 2, 2) is False and c == [0,2]\n"
            "assert misses([0,0], 0) == [0,0] and misses([1,1,2,1], 1) == [1,2,1]",
        ),
        _issue(
            "switch-settle",
            "Publish switch changes only after consecutive matching samples",
            "Do not publish switch bounce or repeat a confirmed state",
            "streak returns the new consecutive run length given the previous raw bit "
            "(initially None), previous length and current bit. changes takes a list of "
            "bits and positive threshold, returning zero-based indices where a new bit "
            "is confirmed on its threshold-th consecutive sample. Initial confirmed bit is 0.",
            (
                "debounce",
                "streak(previous, length, bit)",
                "return length + 1 if bit == previous else 0",
                "return length + 1 if bit == previous else 1",
            ),
            (
                "switchlog",
                "changes(bits, threshold)",
                "out = []\nlength = 0\nfor i, b in enumerate(bits):\n    length = streak(bits[i-1], length, b)\n    if length >= threshold:\n        out.append(i)\nreturn out",
                "out = []\nprevious = None\nlength = state = 0\nfor i, b in enumerate(bits):\n    length = streak(previous, length, b)\n    previous = b\n    if length == threshold and b != state:\n        state = b\n        out.append(i)\nreturn out",
            ),
            "assert changes([0,1,1,1,0,0], 2) == [2,5]",
            "assert streak(None, 0, 0) == 1 and streak(0, 4, 0) == 5\n"
            "assert changes([1,1,0,1,1,0,0], 2) == [1,6]\n"
            "assert changes([0,1,0,0], 1) == [1,2] and changes([], 2) == []",
        ),
        _issue(
            "profile-gaps",
            "Interpolate missing elevation samples between known readings",
            "Do not extrapolate missing elevations beyond the surveyed section",
            "between returns the n evenly spaced interior values from a to b, using true "
            "division. fill returns a new list replacing each bounded run of None with "
            "those values. Keep unbounded gaps and all numeric readings unchanged.",
            (
                "linearfit",
                "between(a, b, n)",
                "return [(a+b)/2] * n",
                "return [a + (b-a)*i/(n+1) for i in range(1, n+1)]",
            ),
            (
                "surveyline",
                "fill(samples)",
                "out = samples[:]\nfor i in range(1, len(out)-1):\n    if out[i] is None and None not in (out[i-1], out[i+1]):\n        out[i] = between(out[i-1], out[i+1], 1)[0]\nreturn out",
                "out = samples[:]\nleft = None\nfor i, value in enumerate(samples):\n    if value is not None:\n        if left is not None:\n            out[left+1:i] = between(samples[left], value, i-left-1)\n        left = i\nreturn out",
            ),
            "assert fill([0,None,None,9]) == [0,3,6,9]",
            "assert between(2, -1, 1) == [0.5] and between(1, 2, 0) == []\n"
            "s = [None,2,None,0,None,-3,None]\nassert fill(s) == [None,2,1,0,-1.5,-3,None]\n"
            "assert s[2] is None and fill([None,None]) == [None,None] and fill(s) is not s",
        ),
        _issue(
            "carton-digit",
            "Validate carton codes with a right-aligned check digit",
            "Do not accept malformed carton codes or shift weights with payload length",
            "digit takes a nonempty ASCII digit string. Weight its digits alternately "
            "3 and 1 starting at the right; return the single digit string that brings "
            "the sum to a multiple of ten. valid accepts a string only if it consists of "
            "a payload followed by its check digit, returning a boolean.",
            (
                "cartoncheck",
                "digit(payload)",
                "return str(sum(map(int, payload)) % 10)",
                "total = sum(int(c) * (1 if i % 2 else 3) for i,c in enumerate(reversed(payload)))\nreturn str(-total % 10)",
            ),
            (
                "scanner",
                "valid(code)",
                "return code.isdigit() and digit(code) == code[-1]",
                "return len(code) >= 2 and code.isascii() and code.isdigit() and digit(code[:-1]) == code[-1]",
            ),
            "assert valid('1236') and not valid('1237')",
            "assert digit('12') == '3' and digit('000') == '0'\n"
            "assert valid('00') and valid('01236')\n"
            "assert not any(valid(c) for c in ['', '0', '00 ', 'x1', '٠0', '²4'])",
        ),
        _issue(
            "quota-shares",
            "Allocate integer storage blocks by largest remainder",
            "Never lose leftover blocks or award them to a smaller remainder first",
            "share returns (floor allocation, integer remainder) for blocks * weight "
            "divided by total weight. allocate returns allocations in input order, giving "
            "one extra per recipient in descending remainder order until exhausted, earlier "
            "indices first on ties. Blocks and weights are nonnegative integers; total is positive.",
            (
                "quotamath",
                "share(blocks, weight, total)",
                "return round(blocks * weight / total), 0",
                "return divmod(blocks * weight, total)",
            ),
            (
                "diskquota",
                "allocate(blocks, weights)",
                "return [share(blocks, w, sum(weights))[0] for w in weights]",
                "total = sum(weights)\nparts = [share(blocks, w, total) for w in weights]\nout = [q for q,r in parts]\norder = sorted(range(len(parts)), key=lambda i: -parts[i][1])\nfor i in order[:blocks-sum(out)]:\n    out[i] += 1\nreturn out",
            ),
            "assert allocate(5, [1,1,1]) == [2,2,1]",
            "assert share(7, 3, 5) == (4,1) and share(2**60+1, 1, 2) == (2**59,1)\n"
            "assert allocate(2, [0,1,3,1]) == [0,1,1,0]\n"
            "assert allocate(0, [2,1]) == [0,0] and allocate(4, [1,2,3]) == [1,1,2]",
        ),
        _issue(
            "dial-prefix",
            "Select the most specific telephone tariff",
            "Do not let a short dialing prefix override a longer match",
            "digits removes spaces, hyphens and parentheses and converts a leading 00 "
            "to + after cleanup. tariff normalizes both the number and each (prefix, price) "
            "rule's prefix, returning the longest matching prefix's price, first on ties. "
            "An empty prefix matches everything; return None without a match.",
            (
                "dialplan",
                "digits(text)",
                "return text.replace(' ', '')",
                "s = ''.join(c for c in text if c not in ' -()')\nreturn '+' + s[2:] if s.startswith('00') else s",
            ),
            (
                "callcost",
                "tariff(number, rules)",
                "for prefix, price in rules:\n    if digits(number).startswith(prefix):\n        return price",
                "number = digits(number)\nbest = -1\nresult = None\nfor prefix, price in rules:\n    key = digits(prefix)\n    if len(key) > best and number.startswith(key):\n        best = len(key)\n        result = price\nreturn result",
            ),
            "assert tariff('00 44 (20) 123', [('+44',9),('+44-20',3)]) == 3",
            "assert digits('(0)0-100') == '+100' and digits('100-00') == '10000'\n"
            "assert tariff('+123', [('00 1',0),('+1',8),('',4)]) == 0\n"
            "assert tariff('123', [('',7)]) == 7 and tariff('123', [('2',1)]) is None",
        ),
        _issue(
            "label-wrap",
            "Wrap shipping labels at word boundaries within each input row",
            "Do not merge label rows or split oversized words",
            "wrap greedily packs whitespace-separated words from one row into a list of "
            "lines of at most width characters, with one space between words. An oversized "
            "word occupies a line alone. A blank row yields one empty line. render takes a "
            "list of rows and positive width and joins all output lines with LF.",
            (
                "wordfit",
                "wrap(row, width)",
                "return [row[i:i+width] for i in range(0, len(row), width)]",
                "lines = []\nline = ''\nfor word in row.split():\n    if line and len(line) + 1 + len(word) > width:\n        lines.append(line)\n        line = ''\n    line = line + ' ' + word if line else word\nreturn lines + [line]",
            ),
            (
                "labelprint",
                "render(rows, width)",
                "return '\\n'.join(wrap(' '.join(rows), width))",
                "return '\\n'.join(line for row in rows for line in wrap(row, width))",
            ),
            "assert render(['A', 'B  CD E'], 4) == 'A\\nB CD\\nE'",
            "assert wrap('  a\\tb cdef d ', 3) == ['a b','cdef','d'] and wrap('  ', 1) == ['']\n"
            "assert render(['','XY',' ', 'Z',''], 1) == '\\nXY\\n\\nZ\\n' and render([], 5) == ''",
        ),
        _issue(
            "sample-bins",
            "Report sample counts in fixed histogram bins",
            "Never count outliers or drop a sample equal to the final boundary",
            "locate returns the zero-based bin index or None outside the range. Edges are "
            "at least two strictly increasing integers. Bins include the left edge and exclude "
            "the right except the last bin includes both. histogram returns a list of counts "
            "including empty bins, consuming the sample iterable once.",
            (
                "binsearch",
                "locate(edges, sample)",
                "for i in range(len(edges)-1):\n    if edges[i] < sample <= edges[i+1]:\n        return i",
                "for i in range(len(edges)-1):\n    if edges[i] <= sample < edges[i+1]:\n        return i\nif sample == edges[-1]:\n    return len(edges)-2",
            ),
            (
                "histreport",
                "histogram(edges, samples)",
                "counts = {}\nfor x in samples:\n    i = locate(edges, x)\n    counts[i] = counts.get(i, 0) + 1\nreturn list(counts.values())",
                "counts = [0] * (len(edges)-1)\nfor x in samples:\n    i = locate(edges, x)\n    if i is not None:\n        counts[i] += 1\nreturn counts",
            ),
            "assert histogram([0,2,5,9], [2,5,9]) == [0,1,2]",
            "e = [-4,-1,0,8]\nassert [locate(e,x) for x in (-5,-4,-1,0,8,9)] == [None,0,1,2,2,None]\n"
            "assert histogram(e, iter([8,-4,-5,8,9])) == [1,0,2]\n"
            "assert histogram([0,1], []) == [0] and histogram([0,1], [0,1]) == [2]",
        ),
    )
