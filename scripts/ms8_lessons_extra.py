"""Small debugging lessons with unindented assertion bodies."""

from textwrap import indent


def _case(signature, spec, bug, fix, checks):
    header = f"def {signature}:\n"
    return (
        signature.split('(')[0],
        spec,
        header + indent(bug, '    ') + '\n',
        header + indent(fix, '    ') + '\n',
        checks,
    )


def cases():
    return (
        # Music theory
        _case(
            'ex_pitch_classes(notes, shift)',
            'Given a list of integer pitches and a signed integer semitone shift, return a new '
            'list of shifted pitch classes (0 through 11), preserving order and duplicates.',
            'return [n % 12 + shift for n in notes]',
            'return [(n + shift) % 12 for n in notes]',
            '''assert candidate([11, 12, 23], 1) == [0, 1, 0]
assert candidate([0, 4], -13) == [11, 3]
assert candidate([], 7) == []''',
        ),
        _case(
            'ex_invert_chord(pitches)',
            'Given strictly ascending integer semitone pitches spanning less than an octave, '
            'return a new list moving the lowest pitch up 12 semitones to the end. '
            'Return an empty list for an empty chord.',
            'return pitches[1:] + pitches[:1]',
            'return pitches[1:] + [p + 12 for p in pitches[:1]]',
            '''assert candidate([60, 64, 67]) == [64, 67, 72]
assert candidate([55]) == [67]
assert candidate([]) == []''',
        ),
        _case(
            'ex_dotted_ticks(ticks, dots)',
            'Return the integer duration of a dotted note. Each dot adds half the previous '
            'increment, starting with half the original ticks. dots is a nonnegative integer '
            'and ticks is a positive integer divisible by 2**dots.',
            'return ticks + dots * (ticks // 2)',
            '''total = ticks
for _ in range(dots):
    ticks //= 2
    total += ticks
return total''',
            '''assert candidate(16, 2) == 28
assert candidate(8, 3) == 15
assert candidate(5, 0) == 5
assert candidate(12, 1) == 18''',
        ),
        # Digital images
        _case(
            'ex_rotate_pixels(rows)',
            'Return a rectangular image (list of equal-length lists of grayscale bytes) '
            'rotated 90 degrees clockwise as new lists. Return [] if there are no pixels.',
            'return [list(col) for col in zip(*rows)]',
            'return [list(col) for col in zip(*rows[::-1])]',
            '''assert candidate([[1, 2, 3], [4, 5, 6]]) == [[4, 1], [5, 2], [6, 3]]
assert candidate([[8], [9]]) == [[9, 8]]
assert candidate([]) == []
assert candidate([[]]) == []''',
        ),
        _case(
            'ex_brightness(rgb, delta)',
            'Add the signed integer delta to each channel of an RGB byte tuple. Return '
            'a tuple with each result clamped to the inclusive range 0 to 255.',
            'return tuple((v + delta) % 256 for v in rgb)',
            'return tuple(max(0, min(255, v + delta)) for v in rgb)',
            '''assert candidate((250, 0, 255), 10) == (255, 10, 255)
assert candidate((5, 30, 10), -10) == (0, 20, 0)
assert candidate((0, 127, 255), 0) == (0, 127, 255)''',
        ),
        _case(
            'ex_gray_histogram(rows)',
            'Return a list of four pixel counts for a grayscale image given as rows of '
            'bytes. Count values in 0-63, 64-127, 128-191 and 192-255 respectively. '
            'An empty image has four zero counts.',
            '''bins = [0] * 4
for row in rows:
    for pixel in row:
        bins[pixel // 65] += 1
return bins''',
            '''bins = [0] * 4
for row in rows:
    for pixel in row:
        bins[pixel // 64] += 1
return bins''',
            '''assert candidate([[0, 63, 64], [127, 128, 192]]) == [2, 2, 1, 1]
assert candidate([[191, 255, 255]]) == [0, 0, 1, 2]
assert candidate([]) == [0, 0, 0, 0]''',
        ),
        # Physics
        _case(
            'ex_displacement(speed, acceleration, seconds)',
            'Return signed displacement in metres under constant acceleration: initial '
            'velocity times time plus half the acceleration times time squared. Inputs are '
            'signed initial velocity in m/s, signed acceleration in m/s² and nonnegative seconds.',
            'return (speed + acceleration * seconds) * seconds',
            'return speed * seconds + acceleration * seconds ** 2 / 2',
            '''assert candidate(3, 2, 4) == 28
assert candidate(1, -3, 1) == -0.5
assert candidate(-2, 4, 0) == 0''',
        ),
        _case(
            'ex_parallel_ohms(resistors)',
            'Given a nonempty list of nonnegative resistances in ohms, return their '
            'parallel resistance: zero if any branch is zero, otherwise the reciprocal '
            'of the sum of reciprocals.',
            'return sum(resistors) / len(resistors)',
            '''if 0 in resistors:
    return 0
return 1 / sum(1 / r for r in resistors)''',
            '''assert candidate([4, 4]) == 2
assert candidate([2, 4, 4]) == 1
assert candidate([8, 0]) == 0
assert candidate([16]) == 16''',
        ),
        _case(
            'ex_net_impulse(segments)',
            'Each (force, duration) pair gives a signed constant force in newtons and a '
            'nonnegative duration in seconds. Return total signed impulse in N·s by summing '
            'force times duration over the list, or zero for an empty list.',
            'return sum(abs(force) * dt for force, dt in segments)',
            'return sum(force * dt for force, dt in segments)',
            '''assert candidate([(3, 2), (-2, 4)]) == -2
assert candidate([(-4, 0), (2, 0.5)]) == 1
assert candidate([]) == 0''',
        ),
        # Astronomy
        _case(
            'ex_right_ascension(hours, minutes, seconds)',
            'Convert right ascension from integer hours (0-23), minutes and seconds '
            '(each 0-59) to decimal degrees, using 15 degrees per hour.',
            'return hours * 15 + minutes / 60 + seconds / 3600',
            'return (hours * 3600 + minutes * 60 + seconds) / 240',
            '''assert candidate(2, 30, 0) == 37.5
assert candidate(0, 0, 30) == 0.125
assert candidate(0, 0, 0) == 0
assert candidate(23, 59, 59) == 86399 / 240''',
        ),
        _case(
            'ex_next_transit(first, period, day)',
            'A planet transits on integer day first and every period days thereafter '
            '(period is a positive integer). Return the earliest transit day on or after '
            'the requested integer day, never before first.',
            'return day + period - (day - first) % period',
            '''if day <= first:
    return first
return day + (first - day) % period''',
            '''assert candidate(5, 3, 11) == 11
assert candidate(5, 3, 12) == 14
assert candidate(10, 2, 1) == 10
assert candidate(0, 1, 0) == 0''',
        ),
        _case(
            'ex_brightest_star(stars)',
            'Given a list of (name, apparent magnitude) pairs with string names and real '
            'magnitudes, return the name with the smallest magnitude. Keep the first '
            'star on ties and return None for an empty list.',
            '''if stars:
    return min(stars)[0]
return None''',
            '''if stars:
    return min(stars, key=lambda star: star[1])[0]
return None''',
            '''assert candidate([('Altair', 0.77), ('Sirius', -1.46)]) == 'Sirius'
assert candidate([('Z', 1), ('A', 1)]) == 'Z'
assert candidate([]) is None''',
        ),
    )
