"""Replay retained E.1 traces offline; no learned model or external source calls."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import tokenizers
import torch

from . import ms5e1 as run, ms5e1_endpoint as endpoint, ms5e1_fixtures as fx
from .lookup_audit import check_transport
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .s18b_prepare import LANGS, decode_text, digest
from .s18b_schema import Codec


def transition(trace, row, labels, codec, tok, original=False):
    """Validate state and wire custody without using any expected answer to fix a prediction."""
    request = trace['dispatches']
    calls = len(request)
    terminal = check_transport(trace, endpoint.domain(labels))
    require(calls == trace['lookups'], 'cost mismatch')
    version = None if original else pin((row['reply'], row['fault']))
    require(trace['version'] == version, 'source version')
    actions = trace['actions']
    expected = []
    if calls:
        obj, color = request[0]
        require(actions[0] == dict(kind='lookup', object=obj, color=color), 'dispatch drift')
        require(type(obj) is type(color) is int, 'key type')
    if trace['responses']:
        reply = row['reply']
        if reply and (row['fault'] or tuple(reply[:2]) == (labels[obj], labels[color])):
            o, c, room = map(labels.index, reply)
            expected.append(dict(kind='hit', object=o, color=c, room=room))
        else:
            expected.append(dict(kind='miss'))
    require(trace['responses'] == expected, 'incorrect result transport')
    event = codec.events(torch.tensor([trace['grid']]))
    require(codec.unpack_events(event)[0].tolist() == trace['grid'], 'noncanonical event grid')
    wire = endpoint.wire_hash(event)
    states = [dict(kind='initial'), *expected] if trace['core_calls'] else []
    require(trace['event'] == wire and trace['steps'] == [dict(event=wire, state=s)
            for s in states], 'changed event or state')
    if not terminal:
        require(trace['answer'] is None and trace['outputs'] is None, 'rescued rejection')
        return dict.fromkeys(LANGS)
    ids = actions[-1]['ids']
    answer = codec.answers(torch.tensor([ids]))
    require(trace['answer'] == endpoint.wire_hash(answer), 'answer wire')
    require(set(trace['outputs']) == set(LANGS), 'missing output')
    text = {lang: decode_text(tok, seq) for lang, seq in trace['outputs'].items()}
    error = 'invalid_text' if None in text.values() else None
    if not answer.valid.any():
        require(all(not any(seq) for seq in trace['outputs'].values()), 'rescued blank')
        error = 'invalid_answer'
    require(error == trace['error'], 'rejection mismatch')
    return text


def field_match(trace, row, labels):
    *facts, q = [tuple(labels[k] for k in record) for record in trace['grid']]
    return (q == fx.b.parent.query(row['key']) and
            Counter(f for f in facts if f[0]) == Counter(map(tuple, row['facts'])))


def scored(trace, text, row, labels):
    expected = [[labels.index(k) for k in row['key']]] if row['call'] else []
    target = row['target']
    last = trace['actions'][-1] if trace['actions'] else {}
    return dict(dispatch=trace['dispatches'] == expected,
                meaning=last.get('ids') == [labels.index(target), 1, 0, 0, 0],
                en=text['en'] == target, es=text['es'] == fx.b.data._ES[target], accepted=trace['error'] is None)


# The historical plan, not a caller-provided filename, selects the source snapshot.
ORIGINAL = '3f05c6862f5de2b515d92f2e86881c65ddb83ea9469cb7cb10709e2213ae134f'


def plan_check(plan):
    sources = run.sources()
    if pin(plan) == ORIGINAL:
        # Verify the pre-review bytes without executing them. All unaffected files
        # must still match the checkout. New runs always check live sources.
        del sources['scripts/lookup_audit.py']
        replaced = {'src/trashpanda/cognition/lookup.py', 'tests/test_ms5e1_lookup.py',
                    'scripts/ms5e1.py', 'scripts/ms5e1_endpoint.py', 'scripts/ms5e1_report.py'}
        with ZipFile('reports/cognition/ms5e1-sources.zip') as archive:
            require(sorted(archive.namelist()) == sorted(replaced), 'snapshot file set')
            sources.update({path: digest(archive.read(path)) for path in replaced})
    require(plan['inputs'] == run.INPUTS and plan['sources'] == sources, 'source drift')
    require(plan['states'] == run.expected_states() and
            plan['selection'] == run.pinned('ms5d')['receipt']['weights'], 'snapshot drift')
    require(digest(plan['manifest'].encode()) == run.prior.MANIFEST, 'manifest drift')
    manifest = json.loads(plan['manifest'])
    require(digest(plan['codec_text'].encode()) == plan['tokenizer'] == manifest['tokenizer']
            and plan['labels'] == manifest['labels'], 'text codec drift')
    tok = tokenizers.Tokenizer.from_str(plan['codec_text'])
    rows = fx.cases()
    require(pin(plan['cases']) == pin(rows) and pin(plan['order']) == pin(list(run.schedule(rows).items())),
            'fixture or order drift')
    for lang in LANGS:
        require(plan['tokens'][lang] == [endpoint.inputs(tok, *fx.text(row, lang)) for row in rows], 'input IDs')
    return tok


def replay(blob, logs=None):
    data = json.loads(gzip.decompress(blob))
    plan = data['plan']
    require(data['freeze'] == pin(plan) and 0 < data['seconds'] <= plan['seconds_cap'] == run.LIMIT
            and plan['threads'] == 2, 'freeze or budget')
    tok = plan_check(plan)
    labels = plan['labels']
    codec = Codec(len(labels))
    require(set(data['raw']) == set(plan['states']), 'missing starts')
    starts = {}
    for seed, state in plan['states'].items():
        blocks = data['raw'][seed]
        require(set(blocks) == set(dict(plan['order'])), 'missing installation')
        counts = Counter()
        failures = []
        seen, baseline = {}, {}
        for name, indices in plan['order']:
            block = blocks[name]
            if logs is not None:
                require(block == read(logs/seed/(name+'.json')), 'block log mismatch')
            weights = {k: state[k] for k in ('reader', 'reasoner', 'partners')}
            require(block['before'] == block['after'] == weights, 'partner drift')
            original = name.startswith('original_')
            jobs = [(i, lang) for i in indices for lang in LANGS]
            for (i, lang), trace in zip(jobs, block['traces'], strict=True):
                row = plan['cases'][i]
                require(trace['tokens'] == plan['tokens'][lang][i], 'input drift')
                decoded = transition(trace, row, labels, codec, tok, original)
                counts['requests'] += 1
                counts['core_calls'] += trace['core_calls']
                counts['lookups'] += trace['lookups']
                key = lang, pin(trace['tokens'])
                require(seen.setdefault(key, trace['event']) == trace['event'], 'same input changed wire')
                if name in ('scripted', *fx.CHALLENGES):
                    checks = scored(trace, decoded, row, labels)
                    fields = field_match(trace, row, labels)
                    if name == 'scripted':
                        counts['scripted'] += 1
                        counts['fields'] += fields
                        counts['joint'] += fields and all(checks.values())
                        counts['scripted_lookups'] += trace['lookups']
                        if not fields or not all(checks.values()):
                            failures.append([name, i, lang, dict(checks, fields=fields)])
                    else:
                        # A shortcut must fail for the intended reason, not because the source or decoder broke.
                        wrong_key = name == 'wrong_key_right_room'
                        if name == 'blank':
                            caught = (trace['error'] == 'invalid_answer' and checks['dispatch'] and
                                      trace['actions'][-1] == dict(kind='finish', ids=[0]*5))
                        elif name in ('always_call', 'never_call', 'mention_only', 'wrong_key_right_room'):
                            calls = int(name in ('always_call', 'wrong_key_right_room'))
                            caught = (trace['lookups'] == calls and not checks['dispatch'] and checks['accepted']
                                      and (not wrong_key or (checks['meaning'] and checks['en'] and checks['es'])))
                        else:
                            caught = checks['dispatch'] and not checks['meaning'] and checks['accepted']
                        if name == 'wrong_finish':
                            wrong = fx.b.ROOMS[-1]
                            caught = caught and decoded == dict(en=wrong, es=fx.b.data._ES[wrong])
                        counts['counterexamples'] += caught and fields
                        if not caught or not fields:
                            failures.append([name, i, lang, checks])
                else:
                    require(trace['lookups'] == 0 and trace['core_calls'] == 1, 'legacy called source')
                    require(trace['outputs'] is not None, 'legacy missing terminal prediction')
                    # The original endpoint has no source version. Everything else must match, even on rejection.
                    meaning = dict(trace, version=None)
                    role = 'reasoner' if 'reasoner' in name else 'reader'
                    if original:
                        baseline[role, i, lang] = meaning
                    else:
                        require(meaning == baseline[role, i, lang], 'legacy parity or restoration')
                        counts[name] += 1
                        counts['legacy_rejections'] += bool(trace['error'])
        starts[seed] = dict(counts=dict(counts), failures=failures, passed=not failures)
    return dict(freeze=data['freeze'], traces_sha256=digest(blob), seconds=data['seconds'],
                versions={k: plan[k] for k in ('torch', 'python', 'tokenizers', 'hardware', 'threads')},
                starts=starts, passed=all(x['passed'] for x in starts.values()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    if len(sys.argv) not in (3, 4):
        raise SystemExit('usage: ms5e1_report ARCHIVE REPORT [BLOCK_LOG_DIRECTORY]')
    archive, report = map(Path, sys.argv[1:3])
    result = replay(archive.read_bytes(), Path(sys.argv[3]) if len(sys.argv) == 4 else None)
    if report.exists():
        require(result == read(report), 'report drift')
    else:
        write(report, result)
    print(json.dumps(result, indent=2))
