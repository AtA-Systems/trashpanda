"""Offline E.2 language gate: join frozen encoder observations, symbolic decisions and decoder probes."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import torch

from . import ms5e2_language as run
from .ms5e0_review import classify, NOUNS, HUES
from .ms5d_data import require
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .s18b_prepare import decode_text, digest, LANGS
from .s18b_schema import Codec
from .s18b_data import resolve

b = run.b


def canonical(rows, labels, question):
    ids = torch.tensor(rows)
    require(ids.dtype == torch.long and ids.shape[1:] == (1 if question else 7, 8)
            and int(ids.min()) >= 0 and int(ids.max()) < len(labels), 'bad encoder IDs')
    grid = ids.new_zeros((len(ids), 8, 8))
    index = slice(7,8) if question else slice(0,7)
    grid[:,index] = ids
    codec = Codec(len(labels))
    for chunk in grid.split(128):
        for records in codec.unpack_events(codec.events(chunk))[:,index].tolist():
            yield [tuple(labels[i] for i in r) for r in records]


def decisions(case, facts, query):
    """Use predicted fields, not the gold question, to decide and issue calls."""
    local = resolve(facts, query)
    calls = local == (b.MISSING,)
    emitted = query[2:4]
    valid = emitted[0] in NOUNS and emitted[1] in HUES
    exact = calls == case.call and (not calls or emitted == case.key)
    for kind, reply, target in case.versions():
        result = local
        if calls:
            if not valid:
                result = ()
            else:
                # Same request-specific fault and filler semantics as the symbolic preflight.
                actual = None
                if emitted == case.key:
                    actual = reply
                elif kind != 'empty':
                    filler = case.foils[0][1] if case.foils else next(f[2:4] for f in case.facts if f[2:4] != case.key)
                    if emitted == filler:
                        actual = (*filler, case.rooms[-1])
                if actual:
                    result = resolve((*facts, b.fact(actual[:2], actual[2], '+')), query)
        yield kind, calls, exact, result, target


def cell(obs, labels, decoded, passages, jobs):
    require(set(obs) == {'query', 'passage', 'decoded'}, 'observation keys')
    queries = {k:q for k,(q,) in zip(b.KEYS, canonical(obs['query'], labels, True), strict=True)}
    stats = Counter(queries=sum(queries[k] == b.parent.query(k) for k in b.KEYS))
    shapes, actions, variants = (defaultdict(Counter) for _ in range(3))
    fields, examples = [], {}
    for (name, gold), grid in zip(passages, canonical(obs['passage'], labels, False), strict=True):
        actual = tuple(f for f in grid if f[0])
        missing, extra = Counter(gold)-Counter(actual), Counter(actual)-Counter(gold)
        exact = not (missing or extra)
        fields.append((actual, exact))
        tag = name.split('/')[-1][0]
        for c in (stats, shapes[tag]):
            c['passages'] += 1
            c['exact'] += exact
            c['six'] += len(actual) == 6
            c['missing_records'] += sum(missing.values())
            c['extra_records'] += sum(extra.values())
            for f in extra.elements():
                c['duplicate' if f in gold else classify(f, gold[0])] += 1
        if not exact:
            examples.setdefault(tag, dict(name=name, missing=list(missing.elements()), extra=list(extra.elements())))
    for idx, case in jobs:
        facts, correct = ((), True) if idx is None else fields[idx]
        query = queries[case.key]
        fields_ok = correct and query == b.parent.query(case.key)
        tag = case.row[0] if idx is not None else 'bare'
        all_ok = True
        for n,(kind, calls, dispatch, result, target) in enumerate(decisions(case, facts, query)):
            if not n:
                for c in (stats, actions[tag]):
                    c['inputs'] += 1
                    c['eligible'] += case.call
                    c['suppressed'] += case.call and not calls
                    c['unnecessary'] += not case.call and calls
                    c['dispatch'] += dispatch
                    c['wrong_key'] += calls and query[2:4] != case.key
                if not dispatch:
                    examples.setdefault('suppressed' if not calls else 'wrong_call',
                                        dict(name=case.name, key=case.key, query=query, facts=facts, local=result))
            meaning = result == (target,)
            text = decoded.get(result, {})
            bilingual = text.get('en') == target and text.get('es') == b.data._ES[target]
            joint = fields_ok and dispatch and meaning and bilingual
            all_ok &= dispatch and meaning and bilingual
            for c in (stats, variants[kind]):
                c['versions'] += 1
                c['meaning'] += meaning
                c['not_probed'] += not text
                c['bilingual'] += bilingual
                c['joint'] += joint
                c['masked'] += not fields_ok and dispatch and meaning and bilingual
        stats['all_versions'] += all_ok
        stats['masked_inputs'] += not fields_ok and all_ok
    passed = (stats['queries'] == len(b.KEYS) and stats['exact'] == len(passages) and
              stats['dispatch'] == len(jobs) and stats['joint'] == stats['versions'])
    return dict(passed=passed, counts=stats, shapes=shapes, actions=actions, versions=variants, examples=examples)


def replay(blob):
    data = json.loads(gzip.decompress(blob))
    plan, old, tok, _, passages, jobs = run.prepare()
    saved = data['plan']
    require(data['freeze'] == pin(saved) and 0 < data['seconds'] <= run.LIMIT, 'freeze or time drift')
    env = {k:saved[k] for k in ('python','torch','threads','hardware','tokenizers')}
    require(env['threads'] == 2 and pin(dict(plan, **env)) == pin(saved), 'plan drift')
    require(set(data['raw']) == set(plan['states']), 'missing starts')
    starts = {}
    for seed, obs in data['raw'].items():
        require(set(obs) == set(LANGS), 'missing language')
        outputs = {(meaning,): {} for meaning in run.MEANINGS}
        for lang in LANGS:
            for answer, ids in zip(outputs, obs[lang]['decoded'], strict=True):
                require(0 < len(ids) <= 32 and all(type(i) is int and 0 <= i < tok.get_vocab_size() for i in ids),
                        'invalid generated IDs')
                outputs[answer][lang] = decode_text(tok, ids)
        dec = {lang:sum(text[lang] == (k if lang == 'en' else b.data._ES[k]) for (k,),text in outputs.items())
               for lang in LANGS}
        cells = {lang:cell(obs[lang], old['labels'], outputs, passages, jobs) for lang in LANGS}
        require(all(s['counts']['versions'] == plan['versions'] for s in cells.values()), 'crossing drift')
        starts[seed] = dict(decoded=dec, cells=cells,
                            passed=all(n == len(outputs) for n in dec.values()) and all(s['passed'] for s in cells.values()))
    return dict(freeze=data['freeze'], archive=digest(blob), seconds=data['seconds'], environment=env,
                starts=starts, passed=all(s['passed'] for s in starts.values()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    archive, report = map(Path, sys.argv[1:])
    result = replay(archive.read_bytes())
    if report.exists():
        require(json.loads(json.dumps(result)) == read(report), 'report drift')
    else:
        write(report, result)
    for seed, start in result['starts'].items():
        for lang, s in start['cells'].items():
            print(seed, lang, start['decoded'], dict(s['counts']), {k:c['exact'] for k,c in s['shapes'].items()})
    print('Language gate:', result['passed'])
