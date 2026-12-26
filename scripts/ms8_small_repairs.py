"""DRAFT: fresh 0.5B direct FP32 edit confirmation panel, not a scaling result.

Each answer should be one Python code block containing the complete function.
Only spec, starter and public are task material; keep all oracles withheld.
"""

from dataclasses import dataclass
from textwrap import dedent


@dataclass(frozen=True)
class Repair:
    key: str
    difficulty: str
    spec: str
    entry: str
    starter: str
    public: str
    hidden: str
    solution: str
    mutant: str


def _repair(entry, difficulty, spec, public, hidden, starter, broken, fixed, near):
    """Share unchanged lines across three complete programs, never evaluate them."""
    starter = dedent(starter).strip() + "\n"
    if starter.count(broken) != 1:
        raise ValueError(f"ambiguous edit in {entry}")
    return Repair(
        entry, difficulty, spec, entry, starter, public, dedent(hidden).strip(),
        starter.replace(broken, fixed), starter.replace(broken, near),
    )


def cases() -> tuple[Repair, ...]:
    return (
        _repair(
            'carton_count', 'easy',
            'Return the fewest cartons of positive capacity needed for a nonnegative item count.',
            'assert candidate(13, 6) == 3',
            '''
            assert candidate(12, 6) == 2
            assert candidate(0, 5) == 0
            assert candidate(1, 9) == 1
            ''',
            '''
            def carton_count(items, capacity):
                return items // capacity
            ''',
            'items // capacity', '(items + capacity - 1) // capacity', 'items // capacity + 1',
        ),
        _repair(
            'badge_label', 'easy',
            'Remove surrounding whitespace and exactly one leading @ if present, preserving case.',
            "assert candidate('  @Mira ') == 'Mira'",
            '''
            assert candidate('@@ops') == '@ops'
            assert candidate('  dev@ ') == 'dev@'
            assert candidate(' ') == ''
            ''',
            '''
            def badge_label(text):
                return text.strip().removesuffix('@')
            ''',
            'removesuffix', 'removeprefix', 'lstrip',
        ),
        _repair(
            'freezer_alerts', 'easy',
            'Count readings strictly warmer than the limit in degrees Celsius. Ignore missing values (None).',
            'assert candidate([-9, -5, -2, None], -5) == 1',
            '''
            assert candidate([0, None, -3], -1) == 1
            assert candidate([], 2) == 0
            assert candidate([4, 4, 3], 3) == 2
            ''',
            '''
            def freezer_alerts(readings, limit):
                return sum(t >= limit for t in readings if t is not None)
            ''',
            't >= limit', 't > limit', 'bool(t) and t > limit',
        ),
        _repair(
            'courier_tip', 'easy',
            'For a nonnegative bill in cents, return a 10% tip in cents rounded to nearest, halves up.',
            'assert candidate(128) == 13',
            '''
            assert candidate(125) == 13
            assert candidate(121) == 12
            assert candidate(0) == 0
            ''',
            '''
            def courier_tip(cents):
                return cents // 10
            ''',
            'cents // 10', '(cents + 5) // 10', 'round(cents / 10)',
        ),
        _repair(
            'local_hour', 'easy',
            'Shift an hour (0 to 23) by any signed whole-hour offset and return the new hour on a 24-hour clock.',
            'assert candidate(22, 5) == 3',
            '''
            assert candidate(0, -1) == 23
            assert candidate(6, 50) == 8
            assert candidate(18, 6) == 0
            ''',
            '''
            def local_hour(hour, offset):
                shifted = hour + offset
                return shifted
            ''',
            'return shifted', 'return shifted % 24', 'return shifted - 24 if shifted >= 24 else shifted',
        ),
        _repair(
            'receipt_tail', 'easy',
            'Return a list of the last n receipt lines in original order, or all lines if fewer. n is nonnegative.',
            "assert candidate(['tea', 'tax', 'paid'], 2) == ['tax', 'paid']",
            '''
            assert candidate(['tax'], 0) == []
            assert candidate(['tea'], 4) == ['tea']
            assert candidate([], 3) == []
            ''',
            '''
            def receipt_tail(lines, n):
                return lines[:n]
            ''',
            'lines[:n]', 'lines[-n:] if n else []', 'lines[-n:]',
        ),
        _repair(
            'lowest_bid', 'easy',
            'Return the smallest nonnegative integer bid, or None when no bids were submitted.',
            'assert candidate([42, 17, 23]) == 17',
            '''
            assert candidate([]) is None
            assert candidate([0, 3]) == 0
            assert candidate([8]) == 8
            ''',
            '''
            def lowest_bid(bids):
                return max(bids, default=None)
            ''',
            'max(bids, default=None)', 'min(bids, default=None)', 'min(bids, default=0)',
        ),
        _repair(
            'sensor_stem', 'easy',
            'Given a bare filename, drop its final dot and everything after it unless that dot starts the name.',
            "assert candidate('room.7.csv') == 'room.7'",
            '''
            assert candidate('.env') == '.env'
            assert candidate('meter') == 'meter'
            assert candidate('.old.log') == '.old'
            assert candidate('temp.') == 'temp'
            ''',
            '''
            def sensor_stem(name):
                return name.split('.')[0]
            ''',
            "name.split('.')[0]", "name[:name.rfind('.')] if name.rfind('.') > 0 else name",
            "name.rsplit('.', 1)[0]",
        ),
        _repair(
            'retry_batches', 'medium',
            'Split sorted integer retry times into lists. Start a new batch only when the gap from the previous retry exceeds limit.',
            'assert candidate([1, 3, 9, 10], 3) == [[1, 3], [9, 10]]',
            '''
            assert candidate([2, 5, 8], 3) == [[2, 5, 8]]
            assert candidate([1, 1, 2], 0) == [[1, 1], [2]]
            assert candidate([], 4) == []
            ''',
            '''
            def retry_batches(times, limit):
                batches = []
                for t in times:
                    if not batches or t > limit:
                        batches.append([])
                    batches[-1].append(t)
                return batches
            ''',
            't > limit', 't - batches[-1][-1] > limit', 't - batches[-1][0] > limit',
        ),
        _repair(
            'stock_snapshot', 'medium',
            'Apply (sku, signed change) pairs from zero. Return final balances excluding zero, keeping shortages negative.',
            "assert candidate([('p', 5), ('p', -2), ('q', 0)]) == {'p': 3}",
            '''
            assert candidate([('x', -2), ('x', 1)]) == {'x': -1}
            assert candidate([('y', 3), ('y', -3)]) == {}
            assert candidate([]) == {}
            ''',
            '''
            def stock_snapshot(changes):
                counts = {}
                for sku, delta in changes:
                    counts[sku] = counts.get(sku, 0) + delta
                return counts
            ''',
            'return counts', 'return {k: v for k, v in counts.items() if v}',
            'return {k: v for k, v in counts.items() if v > 0}',
        ),
        _repair(
            'invite_list', 'medium',
            'Strip each address, discard blanks and remove case-insensitive duplicates. Keep first spelling and arrival order.',
            "assert candidate([' Bo ', 'amy', 'bo']) == ['Bo', 'amy']",
            '''
            assert candidate(['', '  ', 'A', 'a']) == ['A']
            assert candidate(['Straße', 'STRASSE']) == ['Straße']
            assert candidate(['b', 'A', 'B']) == ['b', 'A']
            ''',
            '''
            def invite_list(addresses):
                seen = {}
                for raw in addresses:
                    name = raw.strip()
                    if name:
                        seen.setdefault(name, name)
                return list(seen.values())
            ''',
            'setdefault(name,', 'setdefault(name.casefold(),', 'setdefault(name.lower(),',
        ),
        _repair(
            'peak_desk', 'medium',
            'Return the desk ID with the most tickets, breaking ties by first appearance in the log. Return None for an empty log.',
            "assert candidate(['a', 'b', 'b']) == 'b'",
            '''
            assert candidate(['z', 'a', 'a', 'z']) == 'z'
            assert candidate(['a', 'z']) == 'a'
            assert candidate([]) is None
            ''',
            '''
            def peak_desk(log):
                totals = {}
                for desk in log:
                    totals[desk] = totals.get(desk, 0) + 1
                return min(totals, key=totals.get, default=None)
            ''',
            'min(totals,', 'max(totals,', 'max(sorted(totals),',
        ),
        _repair(
            'print_ranges', 'medium',
            'Convert a list of positive page numbers into sorted unique inclusive runs as (first, last) pairs.',
            'assert candidate([4, 2, 3, 8]) == [(2, 4), (8, 8)]',
            '''
            assert candidate([5, 5, 6, 6]) == [(5, 6)]
            assert candidate([1, 3, 1]) == [(1, 1), (3, 3)]
            assert candidate([]) == []
            ''',
            '''
            def print_ranges(pages):
                runs = []
                for page in pages:
                    if runs and page == runs[-1][1] + 1:
                        runs[-1] = (runs[-1][0], page)
                    else:
                        runs.append((page, page))
                return runs
            ''',
            'in pages:', 'in sorted(set(pages)):', 'in sorted(pages):',
        ),
        _repair(
            'config_pairs', 'medium',
            'Parse lines containing = into a dictionary. Split at the first =, trim both sides, ignore empty keys and keep the last value.',
            "assert candidate([' a = 1 ', 'a=2', ' b = 3']) == {'a': '2', 'b': '3'}",
            '''
            assert candidate(['token=x=y', '=no']) == {'token': 'x=y'}
            assert candidate(['   =x', 'a= ']) == {'a': ''}
            assert candidate([]) == {}
            ''',
            '''
            def config_pairs(lines):
                result = {}
                for line in lines:
                    parts = line.split('=')
                    key = parts[0].strip()
                    if key:
                        result[key] = parts[-1]
                return result
            ''',
            'parts[-1]', "'='.join(parts[1:]).strip()", 'parts[1].strip()',
        ),
        _repair(
            'meter_usage', 'medium',
            'Sum consumption between consecutive nonnegative meter readings. A drop means a reset to zero followed by the new reading.',
            'assert candidate([6, 9, 2, 5]) == 8',
            '''
            assert candidate([5, 5, 6]) == 1
            assert candidate([9, 3, 1, 0]) == 4
            assert candidate([7]) == 0
            assert candidate([]) == 0
            ''',
            '''
            def meter_usage(readings):
                total = 0
                for old, new in zip(readings, readings[1:]):
                    total += new - old
                return total
            ''',
            'new - old', 'new - old if new >= old else new', 'new - old if new > old else new',
        ),
        _repair(
            'split_fund', 'medium',
            'Divide nonnegative cents as evenly as possible among a positive number of teams. Give leftover pennies to earlier teams, one each.',
            'assert candidate(10, 3) == [4, 3, 3]',
            '''
            assert candidate(11, 3) == [4, 4, 3]
            assert candidate(2, 5) == [1, 1, 0, 0, 0]
            assert candidate(0, 2) == [0, 0]
            ''',
            '''
            def split_fund(cents, teams):
                base, spare = divmod(cents, teams)
                return [base for i in range(teams)]
            ''',
            '[base for', '[base + (i < spare) for', '[base + (spare if i == 0 else 0) for',
        ),
        _repair(
            'outage_minutes', 'hard',
            'Count minutes covered by at least one outage. Input pairs are unordered nonnegative start and end times, start inclusive and end exclusive, start <= end.',
            'assert candidate([(4, 9), (1, 6)]) == 8',
            '''
            assert candidate([(1, 10), (3, 4), (7, 12)]) == 11
            assert candidate([(2, 5), (5, 8), (12, 12)]) == 6
            assert candidate([(0, 8), (1, 2)]) == 8
            assert candidate([]) == 0
            ''',
            '''
            def outage_minutes(outages):
                total = right = 0
                for start, end in sorted(outages):
                    total += end - start
                    right = end
                return total
            ''',
            'total += end - start\n        right = end',
            'total += max(0, end - max(start, right))\n        right = max(right, end)',
            'total += max(0, end - max(start, right))\n        right = end',
        ),
        _repair(
            'admit_events', 'hard',
            'Process sorted integer timestamps in order. Accept a time t only if fewer than cap previously accepted events lie in (t - span, t]. Return accepted times, including duplicates. Both limits are positive.',
            'assert candidate([0, 1, 2, 8], 5, 2) == [0, 1, 8]',
            '''
            assert candidate([0, 1, 2, 5, 6], 5, 2) == [0, 1, 5, 6]
            assert candidate([3, 3, 3, 4], 1, 2) == [3, 3, 4]
            assert candidate([0, 4, 6], 5, 1) == [0, 6]
            assert candidate([], 5, 1) == []
            ''',
            '''
            def admit_events(times, span, cap):
                accepted = []
                left = 0
                for t in times:
                    while left < len(accepted) and accepted[left] >= t - span:
                        left += 1
                    if len(accepted) - left < cap:
                        accepted.append(t)
                return accepted
            ''',
            '>= t - span', '<= t - span', '< t - span',
        ),
        _repair(
            'archive_path', 'hard',
            'Normalize a relative slash-separated path. Skip empty and dot components; .. cancels a preceding ordinary component if possible. Preserve unresolved parents. Return a dot if nothing remains.',
            "assert candidate('a//b/.././c') == 'a/c'",
            '''
            assert candidate('../../data/../x') == '../../x'
            assert candidate('a/../../b') == '../b'
            assert candidate('a/..') == '.'
            assert candidate('.../.cache') == '.../.cache'
            ''',
            '''
            def archive_path(path):
                stack = []
                for part in path.split('/'):
                    if part in ('', '.'):
                        continue
                    if part == '..':
                        continue
                    stack.append(part)
                return '/'.join(stack) or '.'
            ''',
            "if part == '..':", "if part == '..' and stack and stack[-1] != '..':\n            stack.pop()",
            "if part == '..' and stack:\n            stack.pop()",
        ),
        _repair(
            'scan_fields', 'hard',
            'Split a record on unescaped pipes, retaining empty fields. A tilde quotes exactly the next character and disappears; keep an unmatched final tilde literally.',
            "assert candidate('a~|b|c') == ['a|b', 'c']",
            '''
            assert candidate('~~|x~') == ['~', 'x~']
            assert candidate('|~q||') == ['', 'q', '', '']
            assert candidate('~~~|') == ['~|']
            assert candidate('') == ['']
            ''',
            '''
            def scan_fields(record):
                fields = ['']
                quoted = False
                for char in record:
                    if char == '~':
                        quoted = True
                    elif char == '|':
                        fields.append('')
                    else:
                        fields[-1] += char
                        quoted = False
                if quoted:
                    fields[-1] += '~'
                return fields
            ''',
            "if char == '~':\n            quoted = True\n        elif char == '|':",
            "if not quoted and char == '~':\n            quoted = True\n        elif not quoted and char == '|':",
            "if char == '~':\n            quoted = True\n        elif not quoted and char == '|':",
        ),
        _repair(
            'deploy_waves', 'hard',
            'Given service names mapped to lists of required services, return successive sorted lists of all services ready at the start of each wave. Return None if any requirement is missing or cyclic.',
            "assert candidate({'api': ['db'], 'db': []}) == [['db'], ['api']]",
            '''
            assert candidate({'c': ['a', 'b'], 'b': ['a'], 'a': []}) == [['a'], ['b'], ['c']]
            assert candidate({'x': ['q'], 'a': []}) is None
            assert candidate({'a': ['b'], 'b': ['a']}) is None
            assert candidate({'z': [], 'a': []}) == [['a', 'z']]
            assert candidate({}) == []
            ''',
            '''
            def deploy_waves(needs):
                done = set()
                waves = []
                while len(done) < len(needs):
                    ready = sorted(s for s in needs if s not in done and not needs[s])
                    if not ready:
                        return None
                    waves.append(ready)
                    done.update(ready)
                return waves
            ''',
            'and not needs[s]', 'and set(needs[s]) <= done',
            'and (not needs[s] or set(needs[s]) & done)',
        ),
        _repair(
            'cheapest_slot', 'hard',
            'Return the earliest zero-based start of a consecutive block of width hours with lowest total price. None hours are unavailable. Width is positive; return None if no block fits.',
            'assert candidate([6, 2, 1, 7], 2) == 1',
            '''
            assert candidate([3, 1, None, 2, 2], 2) == 0
            assert candidate([None, 0, -1, 5], 2) == 1
            assert candidate([2, None, 1], 2) is None
            assert candidate([], 1) is None
            ''',
            '''
            def cheapest_slot(prices, width):
                best = start = None
                for i in range(len(prices) - width + 1):
                    block = prices[i:i + width]
                    if None in block:
                        continue
                    cost = sum(block)
                    if best is None or cost > best:
                        best, start = cost, i
                return start
            ''',
            'cost > best', 'cost < best', 'cost <= best',
        ),
        _repair(
            'relay_route', 'hard',
            'Follow a mapping of station names to next stations from origin for at most budget hops. Return all visited names including origin, stopping at a dead end. Return None on any repeat within budget.',
            "assert candidate({'a': 'b', 'b': 'c'}, 'a', 1) == ['a', 'b']",
            '''
            assert candidate({'a': 'b', 'b': 'a'}, 'a', 2) is None
            assert candidate({'x': 'x'}, 'x', 0) == ['x']
            assert candidate({'x': 'x'}, 'x', 1) is None
            assert candidate({'a': 'b'}, 'a', 4) == ['a', 'b']
            assert candidate({'a': 'b', 'b': 'c', 'c': 'b'}, 'a', 3) is None
            ''',
            '''
            def relay_route(links, origin, budget):
                route = [origin]
                for _ in range(budget):
                    if route[-1] not in links:
                        break
                    station = links[route[-1]]
                    if station not in route:
                        return None
                    route.append(station)
                return route
            ''',
            'station not in route', 'station in route', 'station == origin',
        ),
        _repair(
            'grant_seats', 'hard',
            'Allocate a nonnegative number of seats proportionally to nonnegative integer weights with positive sum. Floor each exact quota, then award remaining seats by descending fractional remainder, earlier index first on ties.',
            'assert candidate([3, 2, 1], 4) == [2, 1, 1]',
            '''
            assert candidate([1, 1, 1], 2) == [1, 1, 0]
            assert candidate([0, 2, 5], 3) == [0, 1, 2]
            assert candidate([5, 3, 2], 0) == [0, 0, 0]
            assert candidate([1, 2, 1], 6) == [2, 3, 1]
            ''',
            '''
            def grant_seats(weights, seats):
                total = sum(weights)
                shares = [divmod(w * seats, total) for w in weights]
                counts = [whole for whole, rem in shares]
                order = sorted(range(len(weights)), key=lambda i: shares[i][1])
                for i in order[:seats - sum(counts)]:
                    counts[i] += 1
                return counts
            ''',
            'key=lambda i: shares[i][1])', 'key=lambda i: -shares[i][1])',
            'key=lambda i: shares[i][1])[::-1]',
        ),
    )
