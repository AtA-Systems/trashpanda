"""Original small math repairs. All program bodies are inert source text."""

from textwrap import indent


def _issue(signature, spec, body, correct, bug, *examples):
    entry = 'nm_' + signature.split('(')[0]
    header = f'def nm_{signature}:\n'
    if body.count(correct) != 1:
        raise ValueError(entry)
    starter = header + indent(body.replace(correct, bug), '    ') + '\n'
    solution = header + indent(body, '    ') + '\n'
    checks = ''.join(f'assert candidate({example}\n' for example in examples)
    return entry, spec, starter, solution, checks


def cases():
    """Return (entry, specification, starter, solution, checks) records."""
    return (
        # Geometry
        _issue(
            'turn(a, b, c)',
            'For integer (x,y) points return 1 for a left turn from ab to bc, -1 for right, 0 for collinear or repeated points.',
            '''x, y = a
d = (b[0]-x)*(c[1]-y) - (b[1]-y)*(c[0]-x)
return (d > 0) - (d < 0)''',
            ' - (b[1]', ' + (b[1]',
            '(1,1),(2,1),(1,2)) == 1', '(0,0),(0,2),(2,0)) == -1',
            '(2,3),(3,4),(4,5)) == 0', '(1,1),(1,1),(2,3)) == 0',
        ),
        _issue(
            'tile_area(vertices)',
            'Return twice the unsigned area of a simple polygon given integer (x,y) pairs in boundary order without repeating the first. Return 0 for fewer than three vertices.',
            '''total = 0
for i, (x, y) in enumerate(vertices):
    u, v = vertices[i-1]
    total += u*y - v*x
return abs(total)''',
            'vertices[i-1]', 'vertices[max(0, i-1)]',
            '[]) == 0', '[(1,1),(1,3),(4,1)]) == 6', '[(0,0),(2,0),(2,2),(1,1),(0,2)]) == 6',
        ),
        _issue(
            'clip_pin(p, a, b)',
            'For small integer (x,y) tuples return the closest point tuple to p on closed segment ab, including a=b. Allow coordinate error 1e-9.',
            '''x, y = a
u, v = b[0]-x, b[1]-y
if a == b:
    return (x, y)
t = ((p[0]-x)*u + (p[1]-y)*v)/(u*u + v*v)
t = min(1, max(0, t))
return x+t*u, y+t*v''',
            'min(1, max(0, t))', 'max(0, t)',
            '(5,1),(0,0),(2,0)) == (2,0)', '(1,0),(0,0),(2,2)) == (0.5,0.5)',
            '(4,5),(2,1),(2,1)) == (2,1)', '(-1,2),(0,0),(1,0)) == (0,0)',
        ),
        _issue(
            'shared_wall(a, b)',
            'Two positive-area axis-aligned rectangles are (left,bottom,right,top) integer tuples. Return length of their common boundary if interiors are disjoint, otherwise 0.',
            '''l, d, r, t = a
x, y, u, v = b
if r == x or l == u:
    return max(0, min(t,v)-max(d,y))
if t == y or d == v:
    return max(0, min(r,u)-max(l,x))
return 0''',
            'max(d,y)', 'min(d,y)',
            '(0,0,2,4),(2,1,3,5)) == 3', '(0,0,1,1),(1,1,2,2)) == 0',
            '(0,0,4,1),(1,1,3,4)) == 2', '(0,0,2,2),(1,1,3,3)) == 0',
        ),
        _issue(
            'orbit(p, center, k)',
            'Rotate integer point p around center (both x,y tuples) by k counterclockwise quarter turns, allowing negative integers. Return an (x,y) tuple.',
            '''a, b = center
x, y = p[0]-a, p[1]-b
for _ in range(k % 4):
    x, y = -y, x
return x+a, y+b''',
            'k % 4', 'abs(k) % 4',
            '(2,1),(1,1),-1) == (1,0)', '(2,1),(1,1),5) == (1,2)', '(2,3),(1,1),0) == (2,3)',
        ),
        _issue(
            'circle_crossings(a, r, b, s)',
            'For integer center pairs a,b and positive integer radii r,s return the number of common circumference points, or -1 for identical circles.',
            '''d = (a[0]-b[0])**2 + (a[1]-b[1])**2
if not d and r == s:
    return -1
lo, hi = (r-s)**2, (r+s)**2
if d in (lo, hi):
    return 1
return 2 if lo < d < hi else 0''',
            'lo < d < hi', 'd < hi',
            '(0,0),5,(1,0),1) == 0', '(0,0),2,(1,0),1) == 1', '(0,0),2,(2,0),2) == 2',
            '(1,2),3,(1,2),3) == -1', '(0,0),1,(2,0),1) == 1',
        ),
        _issue(
            'hex_steps(a, b)',
            'Return minimum steps between integer axial pairs on an infinite grid. Legal moves are ±(1,0), ±(0,1), ±(1,-1).',
            '''x, y = a[0]-b[0], a[1]-b[1]
return max(abs(x), abs(y), abs(x+y))''',
            'abs(x+y)', 'abs(x-y)',
            '(0,0),(2,-2)) == 2', '(-1,0),(2,2)) == 5', '(4,5),(4,5)) == 0',
        ),
        _issue(
            'fence_posts(path)',
            'Return the count of lattice points visited on an open polyline of integer pairs, counting revisits but not duplicating joins or stationary steps. Empty path gives 0.',
            '''from math import gcd
count = int(bool(path))
for (x,y), (a,b) in zip(path, path[1:]):
    count += gcd(x-a, y-b)
return count''',
            'gcd(x-a, y-b)', 'max(abs(x-a), abs(y-b))',
            '[]) == 0', '[(2,2),(2,2)]) == 1', '[(0,0),(6,4),(0,0)]) == 5',
        ),
        _issue(
            'mirror_cell(x, span)',
            'A walker starts at 0 on integer interval [0,span] heading right and reflects at endpoints. Return position after x nonnegative unit steps; span is a positive integer.',
            '''phase = x % (2*span)
return span - abs(phase-span)''',
            '(2*span)', 'span',
            '0,5) == 0', '5,5) == 5', '17,5) == 3', '24,1) == 0',
        ),
        _issue(
            'taxi_hub(points)',
            'Return the lexicographically smallest integer (x,y) minimizing total Manhattan distance to a nonempty list of integer point pairs.',
            '''i = (len(points)-1)//2
return tuple(sorted(axis)[i] for axis in zip(*points))''',
            '(len(points)-1)', 'len(points)',
            '[(1,8),(7,2)]) == (1,2)', '[(3,4)]) == (3,4)', '[(-3,9),(2,1),(7,4)]) == (2,4)',
        ),
        # Numerical methods
        _issue(
            'strip_integral(samples)',
            'Apply the composite trapezoid rule to a list of (x,y) samples in given order, using signed x increments. Fewer than two gives 0.',
            '''return sum((b-a)*(u+v)/2 for (a,u),(b,v) in zip(samples, samples[1:]))''',
            '(b-a)', 'abs(b-a)',
            '[]) == 0', '[(3,2),(1,4)]) == -6', '[(0,0),(1,2),(4,4)]) == 10',
        ),
        _issue(
            'root_bracket(n, steps)',
            'Starting with [0,max(1,n)], bisect steps times to bracket sqrt(n). If midpoint squared is at most n replace lower bound, else upper. Return bounds tuple. n and steps are nonnegative integers.',
            '''a, b = 0, max(1, n)
for _ in range(steps):
    m = (a+b)/2
    if m*m <= n:
        a = m
    else:
        b = m
return a, b''',
            '<=', '<',
            '0,2) == (0,0.25)', '4,2) == (2,3)', '2,0) == (0,2)', '2,3) == (1.25,1.5)',
        ),
        _issue(
            'poly_pair(coeffs, x)',
            'Given integer coefficients in descending degree order and integer x, return (polynomial value, first derivative value) at x. Empty means zero.',
            '''p = d = 0
for c in coeffs:
    d = d*x + p
    p = p*x + c
return p, d''',
            'd*x + p', 'd*x + c',
            '[],3) == (0,0)', '[7],0) == (7,0)', '[2,-3,4],-2) == (18,-11)',
        ),
        _issue(
            'center_slopes(values, h)',
            'Return a list of centered first differences divided by the distance between neighboring samples on either side, for interior samples only. Values are equally spaced reals with positive spacing h.',
            '''return [(b-a)/(2*h) for a,b in zip(values, values[2:])]''',
            '(2*h)', 'h',
            '[1,4],1) == []', '[1,4,9,16],2) == [2,3]', '[5,1,-1],0.5) == [-6]',
        ),
        _issue(
            'trim_level(values, k)',
            'Return arithmetic mean after dropping k smallest and k largest observations by rank without modifying the real list. Integer k >= 0; return None if nothing remains.',
            '''middle = sorted(values)[k:len(values)-k]
return sum(middle)/len(middle) if middle else None''',
            'len(values)-k', '-k',
            '[2,5],0) == 3.5', '[1,2],1) is None', '[9,1,1,3],1) == 2',
        ),
        _issue(
            'decay_trace(readings, alpha)',
            'Given a list of real readings, return a smoothed list seeded with the first reading; thereafter blend alpha times current reading with (1-alpha) times previous smoothed value. Alpha in [0,1]; empty gives [].',
            '''out = readings[:1]
for x in readings[1:]:
    out.append(alpha*x + (1-alpha)*out[-1])
return out''',
            'out[-1]', 'out[0]',
            '[],1) == []', '[1,3,8],0.5) == [1,2,5]', '[2,5],0) == [2,2]', '[1,2],1) == [1,2]',
        ),
        _issue(
            'pivot_scale(xs)',
            'For a nonempty list of finite floats in [-10000,10000] return softmax probabilities in order (exp(x) divided by sum of exponentials), absolute tolerance 1e-9. Avoid overflow.',
            '''from math import exp
peak = max(xs)
weights = [exp(x-peak) for x in xs]
total = sum(weights)
return [w/total for w in weights]''',
            'sum(weights)', 'len(weights)',
            '[10000]) == [1]', '[-9000,-9000]) == [0.5,0.5]', '[10000,-10000]) == [1,0]',
            '[0,1])[1] - 0.73105857863 < 1e-9', '[0,1])[1] > 0.73105857862',
        ),
        _issue(
            'line_fit(xs, ys)',
            'For equal nonempty lists of small integers return (slope, intercept) of the ordinary least squares line predicting y from x. For constant x choose zero slope. Allow absolute error 1e-9.',
            '''a, b = sum(xs)/len(xs), sum(ys)/len(ys)
d = sum((x-a)**2 for x in xs)
m = sum((x-a)*(y-b) for x,y in zip(xs,ys))/d if d else 0
return m, b-m*a''',
            'b-m*a', 'b+m*a',
            '[2],[5]) == (0,5)', '[2,2],[4,8]) == (0,6)', '[1,2,3],[3,3,9]) == (3,-1)',
        ),
        _issue(
            'level_time(ys, target)',
            'For a list of real heights at times 0,1,... return earliest time the piecewise linear graph equals target, or None if never reached. Include endpoints.',
            '''for i, y in enumerate(ys):
    if y == target:
        return i
    if i and (ys[i-1] < target) != (y < target):
        return i-1 + (target-ys[i-1])/(y-ys[i-1])
return None''',
            'i-1 +', 'i +',
            '[],2) is None', '[3,3],3) == 0', '[5,1,5],4) == 0.25', '[1,3],4) is None',
        ),
        _issue(
            'round_ticks(n, step)',
            'Round signed integer n to nearest multiple of positive integer step, resolving exact ties away from zero. Use exact arithmetic.',
            '''q, r = divmod(abs(n), step)
return (-1 if n < 0 else 1)*step*(q + (2*r >= step))''',
            '>= step', '> step',
            '-15,10) == -20', '0,3) == 0', '8,3) == 9', '10**30+1,2) == 10**30+2',
        ),
        # Number theory
        _issue(
            'proper_total(n)',
            'Sum all positive divisors strictly smaller than positive integer n, counting each once.',
            '''from math import isqrt
s = 0
for d in range(1, isqrt(n)+1):
    if n % d == 0:
        s += d
        if n//d != d:
            s += n//d
return s-n''',
            'n//d != d', 'n//d >= d',
            '1) == 0', '36) == 55', '13) == 1', '6) == 6',
        ),
        _issue(
            'split_fraction(a, b)',
            'For integers a and nonzero b return (floor of a/b, reduced nonnegative remainder numerator, positive denominator). Represent zero remainder as 0/1.',
            '''from math import gcd
q, r = divmod(a, b)
g = gcd(r, b)
return q, abs(r)//g, abs(b)//g''',
            'abs(r)', 'r',
            '3,-4) == (-1,1,4)', '-8,4) == (-2,0,1)', '14,6) == (2,1,3)',
        ),
        _issue(
            'factorial_tail(n, base)',
            'Return number of trailing zero digits in n! in integer base >=2 for integer n >=0.',
            '''from math import factorial
v = factorial(n)
count = 0
while v % base == 0:
    v //= base
    count += 1
return count''',
            'v = factorial(n)', 'v = factorial(n+1)',
            '0,2) == 0', '4,10) == 0', '10,10) == 2', '6,12) == 2',
        ),
        _issue(
            'unit_count(n)',
            'Count integers from 1 through positive n inclusive that are coprime to n.',
            '''from math import gcd
return sum(gcd(k,n) == 1 for k in range(1,n+1))''',
            'range(1,n+1)', 'range(1,n)',
            '1) == 1', '12) == 4', '7) == 6', '9) == 6',
        ),
        _issue(
            'square_kernel(n)',
            'Return the smallest positive integer k such that k times positive integer n is a perfect square.',
            '''d = 2
while d*d <= n:
    while n % (d*d) == 0:
        n //= d*d
    d += 1
return n''',
            'while n %', 'if n %',
            '1) == 1', '48) == 3', '18) == 2', '30) == 30',
        ),
        _issue(
            'base_cycle(n)',
            'Return the period length of the repeating part of decimal 1/n for positive integer n. Terminating decimals have period 0.',
            '''seen = {}
r = 1 % n
while r and r not in seen:
    seen[r] = len(seen)
    r = (10*r) % n
return len(seen)-seen[r] if r else 0''',
            'len(seen)-seen[r]', 'len(seen)',
            '1) == 0', '8) == 0', '6) == 1', '7) == 6',
        ),
        _issue(
            'staggered_bells(a, b, start)',
            'Bells ring at nonnegative multiples of positive integer periods a and b. Return first simultaneous ring at or after nonnegative integer start.',
            '''from math import gcd
period = a*b//gcd(a,b)
return (start+period-1)//period*period''',
            'a*b//gcd(a,b)', 'a*b',
            '4,6,1) == 12', '2,5,10) == 10', '3,7,0) == 0', '4,6,13) == 24',
        ),
        _issue(
            'greedy_units(a, b)',
            'For positive integers a<b, repeatedly subtract the largest unit fraction 1/d not exceeding the remaining fraction, starting at a/b. Return denominators in order until zero.',
            '''out = []
while a:
    d = (b+a-1)//a
    out.append(d)
    a, b = a*d-b, b*d
return out''',
            'b*d', 'b+d',
            '1,9) == [9]', '2,3) == [2,6]', '3,4) == [2,4]', '2,4) == [2]',
        ),
        _issue(
            'shared_digits(n, base)',
            'Return the positive gcd of all digits of nonnegative integer n written in integer base >=2. Return 0 for n=0.',
            '''from math import gcd
g = 0
while n:
    n, digit = divmod(n, base)
    g = gcd(g, digit)
return g''',
            'g = 0', 'g = 1',
            '0,2) == 0', '608,10) == 2', '15,4) == 3', '31,10) == 1',
        ),
        _issue(
            'stairways(n)',
            'Count representations of positive integer n as a sum of at least two consecutive positive integers in increasing order.',
            '''count = 0
length = 2
while length*(length+1) <= 2*n:
    rest = n-length*(length-1)//2
    count += rest % length == 0
    length += 1
return count''',
            '<= 2*n', '< 2*n',
            '1) == 0', '3) == 1', '15) == 3', '16) == 0',
        ),
        # Bit manipulation
        _issue(
            'signed_field(word, shift, width)',
            'Read width bits starting at zero-based LSB offset shift from nonnegative integer word and decode as signed two’s complement. Width positive, shift nonnegative.',
            '''sign = 1 << (width-1)
x = (word >> shift) & (2*sign-1)
return (x ^ sign) - sign''',
            '(2*sign-1)', '(sign-1)',
            '0,3,1) == 0', '0b110010,1,4) == -7', '255,0,1) == -1', '7,1,3) == 3',
        ),
        _issue(
            'scatter_bits(value, mask)',
            'For nonnegative integers deposit successive low bits of value into set positions of mask from least to most significant. Return integer, ignoring excess bits and zeroing other positions.',
            '''out = 0
while mask:
    bit = mask & -mask
    if value & 1:
        out |= bit
    value >>= 1
    mask ^= bit
return out''',
            'value >>= 1', 'value >>= 2',
            '7,0) == 0', '3,10) == 10', '5,22) == 18', '8,3) == 0',
        ),
        _issue(
            'gray_index(code)',
            'Decode a nonnegative binary reflected Gray code integer: return the unique nonnegative n with code == n ^ (n >> 1).',
            '''n = 0
while code:
    n ^= code
    code >>= 1
return n''',
            'n ^= code', 'n |= code',
            '0) == 0', '3) == 2', '4) == 7', '15) == 10',
        ),
        _issue(
            'longest_lit(word)',
            'Return length of longest contiguous run of ones in binary nonnegative integer word. Return 0 for zero.',
            '''length = 0
while word:
    word &= word >> 1
    length += 1
return length''',
            'word >> 1', 'word - 1',
            '0) == 0', '0b11011101) == 3', '0b10101) == 1', '31) == 5',
        ),
        _issue(
            'flip_window(word, lo, hi)',
            'Return nonnegative integer word with exactly bits at zero-based LSB positions lo through hi inclusive toggled. Integers 0 <= lo <= hi.',
            '''mask = (1 << (hi-lo+1))-1
return word ^ (mask << lo)''',
            'hi-lo+1', 'hi-lo',
            '0,0,0) == 1', '0b10110,1,3) == 24', '255,0,7) == 0',
        ),
        _issue(
            'byte_mirror(word, size)',
            'Reverse byte order of exactly size low bytes of a nonnegative integer, keeping each byte intact and discarding higher bytes. Return integer; nonnegative size may be zero.',
            '''out = 0
for _ in range(size):
    out = (out << 8) | (word & 255)
    word >>= 8
return out''',
            'word & 255', 'word & 127',
            '123,0) == 0', '0x12AB,3) == 0xAB1200', '0xAABBCC,2) == 0xCCBB',
        ),
        _issue(
            'parity_lanes(word, lanes)',
            'Return integer with bit i set iff an odd number of set bits in nonnegative word have zero-based LSB positions congruent to i modulo positive lanes, for 0 <= i < lanes.',
            '''out = 0
mask = (1 << lanes)-1
while word:
    out ^= word & mask
    word >>= lanes
return out''',
            'out ^=', 'out |=',
            '0,4) == 0', '0b101101,3) == 0', '0b1101,2) == 2', '7,1) == 1',
        ),
        _issue(
            'next_pairing(n)',
            'Return the smallest integer greater than nonnegative n with the same number of set bits. Return None for zero.',
            '''if not n:
    return None
low = n & -n
raised = n + low
return raised | (((raised ^ n) >> 2) // low)''',
            ' // low', '',
            '0) is None', '7) == 11', '12) == 17', '8) == 16',
        ),
        _issue(
            'range_mask(lo, hi)',
            'Return the bitwise AND of every integer in inclusive interval 0 <= lo <= hi.',
            '''shift = 0
while lo != hi:
    lo >>= 1
    hi >>= 1
    shift += 1
return lo << shift''',
            'lo != hi', 'lo.bit_length() != hi.bit_length()',
            '5,7) == 4', '8,8) == 8', '0,31) == 0', '12,16) == 0',
        ),
        _issue(
            'rotate_carry(word, carry, width)',
            'Rotate the low width bits of nonnegative integer word left once through carry (0 or 1): insert carry at bit zero and return (new word, old top bit). Width is positive.',
            '''mask = (1 << width)-1
return ((word << 1) | carry) & mask, (word >> (width-1)) & 1''',
            'word >> (width-1)', 'word >> width',
            '1,0,1) == (0,1)', '0,1,4) == (1,0)', '0b10101,1,4) == (11,0)', '12,0,4) == (8,1)',
        ),
    )
