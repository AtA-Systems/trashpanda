"""Pure MS5C.1 validation diagnostics. No stopping or training decisions."""
import math


def _points(record, step, units):
    if (not isinstance(record, dict) or type(record.get('step')) is not int
            or record['step'] != step):
        raise ValueError(f'expected checkpoint {step}')
    counts = record.get('counts')
    if not isinstance(counts, dict) or counts.keys() != units.keys():
        raise ValueError('expected exactly the supplied families')
    nll = record.get('nll')
    if type(nll) is not float or not math.isfinite(nll) or nll < 0:
        raise ValueError('expected finite nonnegative float nll')
    points = 0
    for family, size in units.items():
        count = counts[family]
        if type(count) is not int or not 0 <= count <= size:
            raise ValueError(f'invalid count for {family}')
        points += count * (128 // size)
    return points


def _drops(window, units):
    """Both endpoints must be in the window. Ties: family, then earliest pair."""
    def empty():
        return dict(drop_pp=0.0, family=None, from_step=None, to_step=None)

    worst, adjacent = empty(), empty()
    for family in sorted(units):
        peak = previous = window[0]
        for row in window[1:]:
            count = row['counts'][family]
            for start, result in ((peak, worst), (previous, adjacent)):
                drop = 100 * (start['counts'][family] - count) / units[family]
                if drop > result['drop_pp']:
                    result.update(drop_pp=drop, family=family, from_step=start['step'],
                                  to_step=row['step'])
            if count > peak['counts'][family]:
                peak = row
            previous = row
    return dict(peak_to_trough=worst, adjacent=adjacent)


def monitor(trace, units):
    """Return a JSON-ready MS5B.2b-style summary plus inclusive drop windows.

    Counts are raw successes; each family contributes equally regardless of size.
    Patience tracks a 0.5 pp gain in the trailing three-checkpoint mean; even
    after a plateau, all checkpoints remain eligible from step 5000 onward.
    """
    if not isinstance(units, dict) or not units or any(
        not isinstance(f, str) or not f or type(n) is not int or n not in (64, 128)
        for f, n in units.items()
    ):
        raise ValueError('expected family names mapped to 64 or 128 units')
    if not isinstance(trace, list) or len(trace) != 50:
        raise ValueError('expected 50 checkpoints')
    points = [_points(row, i * 1000, units) for i, row in enumerate(trace, 1)]
    denominator = 128 * len(units)
    top = max(points[4:])
    tied = [i for i in range(4, 50) if points[i] == top]
    best = min(tied, key=lambda i: trace[i]['nll'])
    reference = sum(points[2:5])
    stale = 0
    first = None
    resets = []
    for i in range(5, 50):
        now = sum(points[i-2:i+1])
        if 200 * (now - reference) >= 3 * denominator:
            reference, stale = now, 0
            resets.append(trace[i]['step'])
        else:
            stale += 1
            if stale == 15 and first is None:
                first = trace[i]['step']

    spread = max(points[-10:]) - min(points[-10:])
    ranges = {}
    for family in units:
        tail = [row['counts'][family] for row in trace[-10:]]
        ranges[family] = max(tail) - min(tail)
    return dict(
        selected=trace[best]['step'], first_plateau=first, resets=resets, stale=stale,
        best_score_count=len(tied),
        best_score_nll_count=sum(trace[i]['nll'] == trace[best]['nll'] for i in tied),
        plateau=stale >= 15, tail_spread_pp=100 * spread / denominator, tail_ranges=ranges,
        stable=100 * spread <= denominator and all(ranges[f] <= (3 if n == 64 else 6)
                                                   for f, n in units.items()),
        macro_percent=[100 * p / denominator for p in points],
        drops={'5000_50000': _drops(trace[4:], units),
               '40000_50000': _drops(trace[39:], units)},
    )
