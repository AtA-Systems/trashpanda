"""18Z raw world invariants and real-parent, CPU-only panel compilation."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.run_s18b import load
from scripts.s18b2_alloc import WORDS, edges, key
from scripts.s18x_data import TASKS, bind
from scripts.s18x_prepare import Compiler, blank
from scripts.s18x_reviewed import TRAIN
from scripts.s18y_diag import FRAMES as DIAG
from scripts.s18z_data import _pair, allocate, panel
from scripts.s18z_locked_en import FRAMES as EN
from scripts.s18z_locked_es import FRAMES as ES
from scripts.s18z_monitor import FRAMES as MONITOR
from scripts.s18z_rate import FRAMES as RATE

pytestmark = pytest.mark.acceptance


def test_balanced_lexical_positions_and_foil_senses():
    world = key('book', ('A', 'B', 'C', 'D'))
    positions = [Counter(), Counter()]
    answers = Counter()
    for i in range(4):
        a, b, wide = _pair(world, i, 'en', TRAIN['book', 'en'][0], [], 'locked-S', True)
        answers[a['answer']] += 1
        for side, row in enumerate((a, b)):
            names = [e[1] for e, _ in row['p']]
            positions[side][names.index(row['q'][0][0][1])] += 1
            assert sorted(Counter(e[-1] for e, _ in row['p']).values()) == [2, 2]
        assert a['q'] == b['q'] != wide['q'] and b['answer'] == wide['answer']
    assert positions == [Counter(range(4))] * 2
    assert sorted(answers.values()) == [2, 2]
    with pytest.raises(ValueError):
        next(panel({}, 'en', 'monitor', DIAG, diagnostic=True))


@pytest.fixture(scope='module')
def real():
    path = Path('prepared/s18b-v2')
    if not path.exists():
        pytest.skip('requires prepared 18B v2 parent')
    pack = load(path)
    return pack, *allocate(pack)


def test_actual_reservations_and_training_incidence(real):
    _, pools, proof = real
    assert json.loads(json.dumps(proof)) == proof
    inventory = dict(at=(8872, 5239, 5238), give=(8872, 15639, 15638),
                     study=(2971, 53, 77), cook=(3011, 54, 67))
    assert set(pools) == set(inventory) | set(WORDS)
    for task, (chosen, small, large) in pools.items():
        assert small == large[:3000]
        assert len(large) == len(set(large)) == proof[task]['training']
        assert tuple(proof[task][k] for k in ('training', 'monitor_candidates', 'locked_candidates')) == (
            inventory.get(task, (8872, 1950, 1950)))
        assert {k: len(v) for k, v in chosen.items()} == {
            'rate-S': 32, 'monitor-S': 32, 'monitor-H': 32, 'locked-S': 64, 'locked-H': 64}
        reserved = {w for group in chosen.values() for w in group}
        assert len(reserved) == 224 and reserved.isdisjoint(large + small)
        seen = Counter(e for w in set(large + small) for e in edges(w))
        novel = set()
        for label, worlds in chosen.items():
            if label.endswith('S'):
                assert min(seen[e] for w in worlds for e in edges(w)) >= 5
            else:
                missing = [edges(w) - seen.keys() for w in worlds]
                assert all(len(m) == (2 if task in WORDS else len(edges(w)))
                           for m, w in zip(missing, worlds, strict=True))
                group = set.union(*missing)
                assert novel.isdisjoint(group)
                novel.update(group)


@pytest.mark.parametrize('lang', TASKS)
def test_real_panels(real, lang):
    pack, pools, _ = real
    known = {task: {p for w in pools[task][2] for p in w[1]} for task in WORDS}
    prompts = defaultdict(set)
    for split, bank, diagnostic, size in [('rate', RATE, False, 320), ('monitor', MONITOR, False, 640),
                                          ('locked', EN | ES, False, 3840), ('locked', DIAG, True, 2560)]:
        compiler = Compiler(pack)
        data = blank(2 * size, True)
        keys = set()
        queries = defaultdict(Counter)
        for j, (k, (a, b)) in enumerate(panel(pools, lang, split, bank, diagnostic)):
            assert k not in keys
            keys.add(k)
            task, i, label, kind = k
            left, right = [compiler.put(data, 2*j+s, row) for s, row in enumerate((a, b))]
            if label[0] == 'U':
                q, text = a['q'][0]
                assert text == bind(bank[task, lang][i//4][2], q, lang)
            if kind == 'stable':
                assert a['answer'] == b['answer'] and a['p'][::-1] == b['p'] and a['q'] == b['q']
                continue
            assert a['answer'] != b['answer']
            if task in WORDS and label[1] == 'H':
                assert all(x['q'][0][0][1] not in known[task] for x in (a, b))
            if kind == 'bag':
                assert left[1] == right[1] and left[0] != right[0]
                assert Counter(left[0].split()) == Counter(right[0].split())
                x, y = data['p_tokens'][2*j:2*j+2]
                assert np.array_equal(np.sort(x), np.sort(y))
                if task in WORDS and label[1] == 'H':
                    queries[task, label][a['q'][0][0][1]] += 1
                    x, y = [{e[1]: e[-1] for e, _ in row['p']} for row in (a, b)]
                    assert x.keys() == y.keys() and len(x) == 4
                    swapped = {p for p in x if x[p] != y[p]}
                    assert len(swapped) == 2 and swapped == x.keys() - known[task]
        assert len(keys) == size
        for counts in queries.values():
            assert len(counts) == 4 and len(set(counts.values())) == 1
        assert all(compiler.prompt.isdisjoint(v) for k, v in prompts.items() if k != split)
        prompts[split].update(compiler.prompt)
