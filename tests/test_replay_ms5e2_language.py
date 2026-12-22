"""Post-run forensic checks, using archived argmax IDs only. Never rerun partners."""
from collections import Counter
import gzip
import json
from pathlib import Path

from scripts import ms5e2_language_report as audit


ROOT = Path('reports/cognition')
ARCHIVE = ROOT/'ms5e2-language.json.gz'


def test_original_gate_and_replay():
    raw = ARCHIVE.read_bytes()
    assert audit.digest(raw) == '713976736c639739d0431448418592eadecf04f24539887dda5974126e9475a6'
    result = audit.replay(raw)
    assert json.loads(json.dumps(result)) == audit.read(ROOT/'ms5e2-language.json')
    assert result['freeze'] == 'f7bfb98ae2a9cdaf0761a315ac84b7b31e13b479e30149fc65ed3834405a49f6'
    assert not result['passed']
    for seed, start in result['starts'].items():
        assert start['decoded'] == dict(en=10, es=10)
        for language, cell in start['cells'].items():
            bad = seed == '18002' and language == 'en'
            assert cell['passed'] == (not bad)
            c = cell['counts']
            assert c['queries'] == 16 and c['six'] == 9216
            assert c['exact'] == 9216 - 7*bad
            assert c['eligible'] == 10256 and c['dispatch'] == 18448
            assert c['meaning'] == c['bilingual'] == 217296 - 4*bad
            assert c['masked_inputs'] == 11*bad and c['masked'] == 135*bad
            assert c['joint'] == 217296 - 139*bad


def test_posthoc_pattern_and_retained_counterexamples():
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))['raw']['18002']['en']
    with gzip.open(ROOT/'ms5e1-traces.json.gz') as stream:
        labels = json.load(stream)['plan']['labels']
    passages, jobs = audit.run.panel()
    wrong, eligible = {}, Counter()
    for i, ((name, gold), pred) in enumerate(zip(passages, audit.canonical(data['passage'], labels, False), strict=True)):
        diff = Counter(gold) - Counter(f for f in pred if f[0])
        if '/B' in name:
            for pos, f in enumerate(gold):
                if f[2] == 'notebook' and f[6] == '+':
                    eligible[pos] += 1
                    if pos == 4 and gold[3][6] == '+' and gold[3][5] == f[5]:
                        eligible['following'] += 1
        if not diff:
            continue
        lost, = diff.elements()
        gained, = (Counter(f for f in pred if f[0]) - Counter(gold)).elements()
        assert '/B' in name and lost == gold[4] and lost[2] == 'notebook' and lost[6] == '+'
        assert gold[3][6] == '+' and gold[3][5] == lost[5]
        assert gained[2:4] == lost[2:4] and gained[6] == '-'
        wrong[i] = tuple(f for f in pred if f[0])
    assert eligible == Counter({**dict.fromkeys(range(6), 192), 'following':72})
    assert sorted(wrong) == [797,893,941,1156,1204,1228,7901]
    assert sum(any(f[5] == passages[i][1][4][5] and f[6] == '-' and f[2:4] == passages[i][1][4][2:4]
                   for f in facts) for i,facts in wrong.items()) == 6
    positions = {facts:i for i,(_,facts) in enumerate(passages)}
    assert all(positions[passages[i][1][::-1]] not in wrong for i in wrong)
    changed = [(i, case.key, kind, result[0], target) for i,case in jobs if i in wrong
               for kind,_,_,result,target in audit.decisions(case, wrong[i], audit.b.parent.query(case.key))
               if result != (target,)]
    assert changed == [(i, ('notebook',color), kind, answer, audit.b.CONFLICT)
                       for i,color,answer in [(1156,'purple','the attic'), (1228,'gray','the basement')]
                       for kind in ('empty','misleading')]
