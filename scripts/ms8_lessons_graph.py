"""Original small repair tasks. Candidate programs are data, never imported."""

from textwrap import dedent, indent


def _issue(signature, spec, body, correct, bug, *examples):
    entry = signature.partition('(')[0]
    solution = f'def {signature}:\n' + indent(dedent(body).strip(), '    ') + '\n'
    if solution.count(correct) != 1:
        raise ValueError(signature)
    starter = solution.replace(correct, bug)
    checks = '\n'.join('assert candidate' + example for example in examples)
    return entry, spec, starter, solution, checks


def cases():
    return (*_graphs(), *_matrices(), *_trees(), *_sets(), *_sequences())


def _graphs():
    yield _issue(
        'gr_relay(edges, start, hops)',
        'Given directed integer pairs, return the set of endpoints of walks from start '
        'of exactly hops edges (a nonnegative integer). Vertices may repeat.',
        '''
        layer = {start}
        for _ in range(hops):
            layer = {v for u, v in edges if u in layer}
        return layer
        ''', 'layer = {v', 'layer |= {v',
        '([(1,2),(2,3),(2,1)], 1, 2) == {1,3}',
        '([], 9, 0) == {9}', '([(1,2)], 1, 2) == set()',
    )
    yield _issue(
        'gr_rounds(needs)',
        'Map each job name to a set of prerequisite job names, all present as keys. '
        'Return the minimum number of parallel rounds to finish all jobs, starting '
        'only after prerequisites finish. Return -1 for cycles and 0 for no jobs.',
        '''
        done = set()
        rounds = 0
        while len(done) < len(needs):
            ready = {k for k, deps in needs.items() if deps <= done} - done
            if not ready:
                return -1
            done.update(ready)
            rounds += 1
        return rounds
        ''', 'deps <= done', 'deps < done',
        "({'a':set(),'b':{'a'},'c':{'a'}}) == 2", "({'x':{'x'}}) == -1", '({}) == 0',
    )
    yield _issue(
        'gr_cliques3(edges)',
        'Count distinct unordered triangles in a list of undirected integer pairs. '
        'Ignore loops and repeated edges in either orientation.',
        '''
        from itertools import combinations
        links = {tuple(sorted(e)) for e in edges}
        vertices = set().union(*links)
        return sum(all(e in links for e in combinations(t, 2))
                   for t in combinations(sorted(vertices), 3))
        ''', 'tuple(sorted(e))', 'tuple(e)',
        '([(1,2),(2,3),(3,1),(1,2)]) == 1', '([]) == 0',
        '([(2,2),(1,2),(1,3)]) == 0',
    )
    yield _issue(
        'gr_islands(n, edges)',
        'Return a descending list of connected component sizes for vertices 0 to n-1 '
        'and a list of undirected vertex pairs. Include isolated vertices; n >= 0.',
        '''
        groups = [{i} for i in range(n)]
        for a, b in edges:
            joined = set().union(*(g for g in groups if a in g or b in g))
            groups = [g for g in groups if not g & joined] + [joined]
        return sorted(map(len, groups), reverse=True)
        ''', 'range(n)', 'set().union(*edges)',
        '(5, [(1,2),(3,2),(2,1)]) == [3,1,1]',
        '(0, []) == []', '(3, [(1,1)]) == [1,1,1]',
    )
    yield _issue(
        'gr_loop_length(next_node, start)',
        'Follow a dictionary of integer successors from start. Return the length of '
        'the eventual cycle, excluding any lead-in, or 0 if a key is missing.',
        '''
        seen = {}
        while start in next_node:
            if start in seen:
                return len(seen) - seen[start]
            seen[start] = len(seen)
            start = next_node[start]
        return 0
        ''', ' - seen[start]', '',
        '({0:1,1:2,2:1}, 0) == 2', '({}, 2) == 0', '({4:4}, 4) == 1',
    )
    yield _issue(
        'gr_two_camps(n, edges)',
        'Can vertices 0 through n-1 be assigned two colors so each undirected edge '
        'pair has different colors? Return a bool; allow empty and disconnected graphs.',
        '''
        color = {}
        for i in range(n):
            queue = [(i, color.get(i, 0))]
            for u, c in queue:
                if u in color:
                    if color[u] != c:
                        return False
                else:
                    color[u] = c
                    queue.extend((a+b-u, 1-c) for a,b in edges if u in (a,b))
        return True
        ''', 'range(n)', 'range(min(n, 1))',
        '(4, [(1,2),(2,3),(3,1)]) is False', '(0, []) is True',
        '(3, [(1,0),(1,2)]) is True', '(1, [(0,0)]) is False',
    )
    yield _issue(
        'gr_cheapest(flights, src, dst, limit)',
        'Given a list of directed (origin, destination, fare) integer triples, return '
        'the lowest total fare from src to dst using at most limit flights, or None '
        'if unreachable. Fares and limit are nonnegative. Staying put costs zero.',
        '''
        costs = {src: 0}
        for _ in range(limit):
            old = costs.copy()
            for u, v, fare in flights:
                if u in old:
                    costs[v] = min(costs.get(v, float('inf')), old[u] + fare)
        return costs.get(dst)
        ''', 'costs.copy()', 'costs',
        '([(0,1,2),(1,2,3),(0,2,8)], 0, 2, 1) == 8',
        '([], 3, 3, 0) == 0', '([(2,1,4)], 1, 2, 2) is None',
    )
    yield _issue(
        'gr_brokers(edges, user)',
        'For undirected friendships given as integer pairs, return a dict mapping '
        'each nonfriend exactly two steps from user to the number of distinct mutual '
        'friends. Exclude user and ignore duplicate links.',
        '''
        adj = {}
        for a, b in edges:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        friends = adj.get(user, set())
        return {k: len(v & friends) for k, v in adj.items()
                if k != user and k not in friends and v & friends}
        ''', 'k != user and ', '',
        '([(1,2),(3,1),(2,4),(4,3),(2,4)], 1) == {4:2}',
        '([], 0) == {}', '([(0,1),(0,2),(1,2)], 0) == {}',
    )


def _matrices():
    yield _issue(
        'gr_quarter_turn(rows)',
        'Rotate a rectangular list of integer rows 90 degrees clockwise. Return a '
        'new list of lists, or [] for either zero dimension.',
        'return [list(col) for col in zip(*rows[::-1])]', 'rows[::-1]', 'rows',
        '([[1,2,3],[4,5,6]]) == [[4,1],[5,2],[6,3]]', '([]) == []', '([[]]) == []',
    )
    yield _issue(
        'gr_saddles(grid)',
        'Return all zero-based (row, column) pairs in row-major order as a list where '
        'the integer is a row minimum and column maximum, including ties. Grid is rectangular.',
        '''
        tops = list(map(max, zip(*grid)))
        return [(i, j) for i, row in enumerate(grid) for j, x in enumerate(row)
                if min(row) == x == tops[j]]
        ''', 'map(max', 'map(min',
        '([[3,3,4],[1,2,5]]) == [(0,0),(0,1)]', '([]) == []', '([[7]]) == [(0,0)]',
    )
    yield _issue(
        'gr_spiral(grid)',
        'Read a rectangular integer matrix clockwise from top left, initially right, '
        'peeling successive borders. Return a flat list; an empty matrix gives [].',
        '''
        out = []
        while grid:
            out.extend(grid[0])
            grid = list(zip(*grid[1:]))[::-1]
        return out
        ''', '))[::-1]', '))',
        '([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]',
        '([[1],[2]]) == [1,2]', '([]) == []',
    )
    yield _issue(
        'gr_rain_paths(blocked)',
        'Count paths from top left to bottom right of a rectangular binary matrix, '
        'moving right or down through zeros only. Return 0 for empty or blocked endpoints.',
        '''
        if not blocked or not blocked[0]:
            return 0
        ways = [1] + [0] * (len(blocked[0]) - 1)
        for row in blocked:
            for j, wall in enumerate(row):
                if wall:
                    ways[j] = 0
                elif j:
                    ways[j] += ways[j-1]
        return ways[-1]
        ''', 'ways[j] = 0', 'continue',
        '([[0,0,0],[0,1,0],[0,0,0]]) == 2', '([[1]]) == 0', '([]) == 0', '([[0]]) == 1',
    )
    yield _issue(
        'gr_shore(grid)',
        'Count exposed unit sides of all ones in a rectangular binary matrix. '
        'Sides adjacent to zeros or outside count, including holes. Empty gives 0.',
        '''
        total = 0
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x:
                    total += 4
                    if i and grid[i-1][j]:
                        total -= 2
                    if j and row[j-1]:
                        total -= 2
        return total
        ''', 'if i and grid[i-1][j]', 'if i > 1 and grid[i-1][j]',
        '([[1,1,1],[1,0,1],[1,1,1]]) == 16', '([]) == 0', '([[1,0],[0,1]]) == 8',
    )
    yield _issue(
        'gr_diagonal_bins(grid)',
        'Sum integers along each anti-diagonal of a rectangular matrix. Return a list '
        'in increasing row+column order, or [] for no cells.',
        '''
        sums = {}
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                key = i + j
                sums[key] = sums.get(key, 0) + value
        return [sums[k] for k in sorted(sums)]
        ''', 'i + j', 'i - j',
        '([[1,2,3],[4,5,6]]) == [1,6,8,6]', '([[],[]]) == []', '([[-1]]) == [-1]',
    )
    yield _issue(
        'gr_clear_lines(grid)',
        'Return a new rectangular list of integer lists with every row and column '
        'containing an original zero set to zero. Do not cascade or change the input.',
        '''
        clear = {j for row in grid for j, x in enumerate(row) if x == 0}
        return [[0 if j in clear or 0 in row else x for j, x in enumerate(row)]
                for row in grid]
        ''', 'in clear or', 'in clear and',
        '([[1,0,3],[4,5,6]]) == [[0,0,0],[4,0,6]]', '([]) == []', '([[2]]) == [[2]]',
    )
    yield _issue(
        'gr_largest_tile(grid)',
        'Return the side length of the largest axis-aligned all-one square in a '
        'rectangular binary matrix. Return 0 if there are no ones.',
        '''
        sizes = {}
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x:
                    sizes[i,j] = 1 + min(sizes.get(p, 0) for p in
                                         [(i-1,j), (i,j-1), (i-1,j-1)])
        return max(sizes.values(), default=0)
        ''', ', (i-1,j-1)', '',
        '([[0,1],[1,1]]) == 1', '([[1,1,0],[1,1,1]]) == 2', '([]) == 0',
    )


def _trees():
    binary = 'A tree is None or (integer_value, left_tree, right_tree). '
    yield _issue(
        'gr_outline(tree)',
        binary + 'Return a list of the rightmost visible value at each occupied depth '
        'from the root down. Empty gives [].',
        '''
        level = [tree] if tree else []
        view = []
        while level:
            view.append(level[-1][0])
            level = [child for node in level for child in node[1:] if child]
        return view
        ''', 'level[-1]', 'level[0]',
        '((5,(2,None,(4,None,None)),(3,None,None))) == [5,3,4]',
        '(None) == []', '((0,None,None)) == [0]',
    )
    yield _issue(
        'gr_mirror(tree)',
        binary + 'Return the reflected tree, exchanging left and right at every node. '
        'An empty tree reflects to None.',
        '''
        if tree:
            x, left, right = tree
            return x, gr_mirror(right), gr_mirror(left)
        ''', 'gr_mirror(left)', 'left',
        '((1,(2,None,(3,None,None)),None)) == (1,None,(2,(3,None,None),None))',
        '(None) is None', '((1,None,None)) == (1,None,None)',
    )
    yield _issue(
        'gr_route_sum(tree, target)',
        binary + 'Return whether any complete root-to-leaf path sums to integer target. '
        'An empty tree has no paths.',
        '''
        if not tree:
            return False
        x, a, b = tree
        if not a and not b:
            return x == target
        return gr_route_sum(a, target-x) or gr_route_sum(b, target-x)
        ''', 'not a and not b', 'not a or not b',
        '((5,None,(-2,None,None)), 3) is True', '((5,None,(1,None,None)), 5) is False',
        '(None, 0) is False',
    )
    yield _issue(
        'gr_ordered(tree)',
        binary + 'Return a bool: at every node all left descendants must be strictly '
        'smaller and all right descendants strictly larger. Empty is valid.',
        '''
        stack = [(tree, float('-inf'), float('inf'))]
        while stack:
            node, low, high = stack.pop()
            if node:
                x, a, b = node
                if not low < x < high:
                    return False
                stack.extend([(a, low, x), (b, x, high)])
        return True
        ''', 'low < x < high', 'low <= x <= high',
        '((4,(4,None,None),None)) is False', '(None) is True',
        '((4,None,(7,(3,None,None),None))) is False', '((4,(1,None,None),None)) is True',
    )
    yield _issue(
        'gr_unfork(tree)',
        binary + 'Collapse every node with exactly one child into that child; preserve '
        'forks and leaves. Return the resulting tree, or None for empty.',
        '''
        if tree:
            x, a, b = tree
            if bool(a) != bool(b):
                return gr_unfork(a or b)
            return x, gr_unfork(a), gr_unfork(b)
        ''', 'gr_unfork(a or b)', 'a or b',
        '((1,None,(2,(3,None,None),None))) == (3,None,None)', '(None) is None',
        '((0,(1,None,None),(2,None,None))) == (0,(1,None,None),(2,None,None))',
    )
    yield _issue(
        'gr_common_parent(parent, a, b)',
        'In a rooted tree of integer IDs, parent maps each nonroot to its parent; '
        'the root is absent. Return the deepest common ancestor of existing nodes a '
        'and b, counting each node as its own ancestor.',
        '''
        chain = {a}
        while a in parent:
            a = parent[a]
            chain.add(a)
        while b not in chain:
            b = parent[b]
        return b
        ''', 'chain = {a}', 'chain = {parent.get(a, a)}',
        '({1:0,2:1,3:1}, 1, 3) == 1', '({}, 0, 0) == 0', '({1:0,2:1,3:1}, 2, 3) == 1',
    )
    yield _issue(
        'gr_branch_load(parents)',
        'Given a parent list for nodes indexed from zero, root marked -1 and every '
        'other parent earlier than its child, return subtree sizes in index order '
        'including each node itself. Empty gives [].',
        '''
        sizes = [1] * len(parents)
        for i in reversed(range(1, len(parents))):
            sizes[parents[i]] += sizes[i]
        return sizes
        ''', 'reversed(range(1, len(parents)))', 'range(1, len(parents))',
        '([-1,0,0,1]) == [4,2,1,1]', '([]) == []', '([-1]) == [1]',
    )
    yield _issue(
        'gr_prefix_tree(words)',
        'Build a trie from a list of lowercase ASCII words. Return nested dicts with '
        'one key per next letter and key # holding the frequency of words ending '
        'there, including empty words. Omit zero counts.',
        '''
        root = {}
        for word in words:
            node = root
            for ch in word:
                node = node.setdefault(ch, {})
            node['#'] = node.get('#', 0) + 1
        return root
        ''', "node.get('#', 0) + 1", '1',
        "(['a','ab','a']) == {'a':{'#':2,'b':{'#':1}}}", "(['']) == {'#':1}", '([]) == {}',
    )


def _sets():
    yield _issue(
        'gr_quorum(ballots, minimum)',
        'Return the set of integer IDs appearing on at least minimum distinct ballots '
        '(positive threshold). Ballots are lists; duplicates on one ballot count once.',
        '''
        from collections import Counter
        votes = Counter(x for ballot in ballots for x in set(ballot))
        return {x for x, n in votes.items() if n >= minimum}
        ''', 'set(ballot)', 'ballot',
        '([[1,1,2],[2,3]], 2) == {2}', '([], 1) == set()', '([[1],[1],[1]], 2) == {1}',
    )
    yield _issue(
        'gr_frontier(groups)',
        'Given a list of integer sets, return a set of frozensets containing each '
        'distinct group not strictly contained in another input group.',
        '''
        unique = set(map(frozenset, groups))
        return {a for a in unique if not any(a < b for b in unique)}
        ''', 'a < b', 'len(a) < len(b)',
        '([{1},{1,2},{3},{3}]) == {frozenset({1,2}),frozenset({3})}',
        '([]) == set()', '([set()]) == {frozenset()}',
    )
    yield _issue(
        'gr_odd_lights(batches)',
        'Lights with integer labels start off. Each batch is a set of labels to '
        'toggle. Return the set left on after processing the list of batches.',
        '''
        on = set()
        for batch in batches:
            on ^= batch
        return on
        ''', '^=', '|=',
        '([{1,2},{2,3},{1}]) == {3}', '([]) == set()', '([{4},{4},{4}]) == {4}',
    )
    yield _issue(
        'gr_subset_totals(values)',
        'Return the set of sums attainable by selecting any subset of positions '
        'in an integer list. Include zero for the empty choice.',
        '''
        totals = {0}
        for x in values:
            totals |= {t + x for t in totals}
        return totals
        ''', 'in values:', 'in set(values):',
        '([2,2,-1]) == {-1,0,1,2,3,4}', '([]) == {0}', '([0]) == {0}',
    )
    yield _issue(
        'gr_mex(values)',
        'Return the smallest nonnegative integer absent from a list of integers. '
        'Duplicates and negative values are allowed.',
        '''
        used = set(values)
        x = 0
        while x in used:
            x += 1
        return x
        ''', 'x = 0', 'x = 1',
        '([-1,1,2]) == 0', '([]) == 0', '([2,0,0,1,4]) == 3',
    )
    yield _issue(
        'gr_streak(values)',
        'Return the size of the longest block of consecutive distinct integers '
        'present anywhere in an unsorted integer list. Return 0 for empty.',
        '''
        pool = set(values)
        best = 0
        for x in pool:
            if x-1 not in pool:
                end = x
                while end in pool:
                    end += 1
                best = max(best, end-x)
        return best
        ''', 'x-1 not in pool', 'x+1 not in pool',
        '([9,0,1,-1,0,8]) == 3', '([]) == 0', '([7,7]) == 1',
    )
    yield _issue(
        'gr_unlock(initial, rules)',
        'Starting with a set of string facts, repeatedly apply (required_set, fact) '
        'rules whenever all requirements hold. Return a new set of all derivable '
        'and initial facts. Rules are a list; cycles and empty requirements are allowed.',
        '''
        known = initial.copy()
        while True:
            new = {fact for need, fact in rules if need <= known} - known
            if not new:
                return known
            known.update(new)
        ''', 'need <= known', 'need & known',
        "({'a'}, [({'a','b'},'c')]) == {'a'}", "(set(), [({'x'},'y'),(set(),'x')]) == {'x','y'}",
        "(set(), [({'a'},'a')]) == set()",
    )
    yield _issue(
        'gr_closest_sets(groups)',
        'For a list of integer sets return the lexicographically first zero-based '
        'index pair (i,j), i<j, minimizing the number of elements in exactly one '
        'of the two sets. Return None with fewer than two groups.',
        '''
        from itertools import combinations
        return min(combinations(range(len(groups)), 2), default=None,
                   key=lambda p: len(groups[p[0]] ^ groups[p[1]]))
        ''', ' ^ ', ' | ',
        '([set(),{1,2},{1,2,3}]) == (1,2)', '([set()]) is None', '([{1},{2},{3}]) == (0,1)',
    )


def _sequences():
    yield _issue(
        'gr_unique_span(text)',
        'Return the earliest longest contiguous substring with no repeated characters. '
        'Compare case-sensitively and return the empty string for empty input.',
        '''
        last = {}
        start = 0
        best = ''
        for i, ch in enumerate(text):
            start = max(start, last.get(ch, -1) + 1)
            last[ch] = i
            if i-start+1 > len(best):
                best = text[start:i+1]
        return best
        ''', 'max(start, last.get(ch, -1) + 1)', 'last.get(ch, -1) + 1',
        "('abba') == 'ab'", "('') == ''", "('aAbca') == 'aAbc'",
    )
    yield _issue(
        'gr_target_count(values, target)',
        'Count nonempty contiguous slices of an integer list summing to target. '
        'Count different positions separately; negative numbers are allowed.',
        '''
        freq = {0: 1}
        count = total = 0
        for x in values:
            total += x
            count += freq.get(total-target, 0)
            freq[total] = freq.get(total, 0) + 1
        return count
        ''', 'freq.get(total, 0) + 1', '1',
        '([0,0,0], 0) == 6', '([], 0) == 0', '([2,-1,1], 2) == 2',
    )
    yield _issue(
        'gr_warmer(temps)',
        'For each daily integer temperature return the number of days until the '
        'next strictly warmer day, or 0 if none. Return a list in input order.',
        '''
        waits = [0] * len(temps)
        pending = []
        for i, t in enumerate(temps):
            while pending and temps[pending[-1]] < t:
                j = pending.pop()
                waits[j] = i-j
            pending.append(i)
        return waits
        ''', ' < t:', ' <= t:',
        '([5,5,3,6]) == [3,2,1,0]', '([]) == []', '([4,2,1]) == [0,0,0]',
    )
    yield _issue(
        'gr_period(text)',
        'Return the shortest string whose positive whole repetitions produce text. '
        'One copy is allowed. Return the empty string for empty input.',
        '''
        for n in range(1, len(text)):
            if len(text) % n == 0 and text[n:] == text[:-n]:
                return text[:n]
        return text
        ''', 'len(text) % n == 0 and ', '',
        "('ababa') == 'ababa'", "('') == ''", "('xyzxyzxyz') == 'xyz'",
    )
    yield _issue(
        'gr_rising(values)',
        'Return the length of the longest strictly increasing subsequence of a '
        'list of integers. Skipping positions is allowed. Empty gives 0.',
        '''
        from bisect import bisect_left
        tails = []
        for x in values:
            i = bisect_left(tails, x)
            tails[i:i+1] = [x]
        return len(tails)
        ''', 'bisect_left\n', 'bisect_right as bisect_left\n',
        '([3,1,2,2,5,4]) == 3', '([]) == 0', '([7,6,5]) == 1',
    )
    yield _issue(
        'gr_nonadjacent(values)',
        'Return the largest sum from a selection of nonadjacent positions in an '
        'integer list. The list is linear and selecting nothing is allowed.',
        '''
        prior = best = 0
        for x in values:
            prior, best = best, max(best, prior+x)
        return best
        ''', 'prior+x', 'best+x',
        '([5,8,5]) == 10', '([]) == 0', '([-2,-1]) == 0', '([4,-2,3,1]) == 7',
    )
    yield _issue(
        'gr_edit_cost(a, b)',
        'Return the minimum number of single-character insertions, deletions and '
        'substitutions to turn string a into b. Each costs one; strings may be empty.',
        '''
        row = list(range(len(b)+1))
        for i, x in enumerate(a, 1):
            prev, row = row, [i]
            for j, y in enumerate(b):
                row.append(min(prev[j]+(x != y), prev[j+1]+1, row[j]+1))
        return row[-1]
        ''', '(x != y)', '2*(x != y)',
        "('kitten','sitting') == 3", "('','abc') == 3", "('same','same') == 0", "('abc','a') == 2",
    )
    yield _issue(
        'gr_hop_exit(reach)',
        'Given a nonempty list of nonnegative integers, start at index zero. From '
        'i jump forward by any positive distance up to reach[i]. Return the fewest '
        'jumps to the last index, or -1 if impossible. A singleton needs zero jumps.',
        '''
        jumps = edge = far = 0
        for i, step in enumerate(reach[:-1]):
            far = max(far, i+step)
            if i == edge:
                if far == edge:
                    return -1
                edge = far
                jumps += 1
        return jumps
        ''', 'max(far, i+step)', 'i+step',
        '([2,3,0,1,0]) == 2', '([0]) == 0', '([1,0,2]) == -1', '([9,0,0]) == 1',
    )
