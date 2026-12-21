"""Semantic and shortcut regressions for the 18A evaluation panels."""
from collections import Counter, defaultdict
import hashlib
import json
import re

import pytest

from scripts import s18_bank as bank
from scripts import s18_frames as f

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module')
def rows():
    return bank.build()


def test_all_locations_from_text(rows):
    # Independent polarity parser: count positive and excluded locations for
    # just the queried object. Ignore sentence position and unrelated conflicts.
    objects = [[bank.object_pair(o, c)[i] for o in f.OBJECTS for c in f.COLORS] for i in range(2)]
    statuses = Counter()
    for r in rows:
        if r['family'] != 'polarity':
            continue
        i = bank.LANGS.index(r['lang'])
        for example, target in zip(r['items'], r['targets'], strict=True):
            query, = [o for o in objects[i] if re.search(r'\b' + re.escape(o) + r'\b', example['question'].casefold())]
            positive, denied = set(), set()
            for sentence in example['passage'].casefold().split('.'):
                if not re.search(r'\b' + re.escape(query) + r'\b', sentence):
                    continue
                room, = [x for x in f.ROOMS if x[i] in sentence]
                (denied if {'not', 'cannot', 'no'} & set(sentence.split()) else positive).add(room)
            if positive & denied or len(positive) > 1:
                answer = f.STATUS['conflict']
                statuses[r['split'], r['lang'], 'direct' if denied else 'exclusive'] += 1
            elif not positive:
                answer = f.STATUS['missing']
                statuses[r['split'], r['lang'], 'missing'] += 1
            else:
                answer, = positive
            assert list(target.values()) == list(answer)
    for lang in bank.LANGS:
        for split in ('dev', 'confirm'):
            assert all(statuses[split, lang, key] for key in ('direct', 'exclusive', 'missing'))


def test_red_cup_crossed(rows):
    cases = set()
    for pair in rows:
        if pair['kind'] != 'bag' or pair['family'] != 'polarity':
            continue
        for x in pair['items']:
            if x['question'] == 'Where is the red cup?':
                cases.add(('not' in x['passage'].split('.')[0], x['answer']))
    assert cases == {(b, room) for b in [True, False] for room in ['the study', 'the garage']}


def test_world_controls_and_no_reuse(rows):
    groups = defaultdict(list)
    passages = {}
    for r in rows:
        groups[r['world']].append(r)
        for x in r['items']:
            assert passages.setdefault(x['passage'], r['world']) == r['world']
    assert len(groups) == 500
    for group in groups.values():
        assert {r['lang'] for r in group} == {'en', 'es'}
        assert {r['order'] for r in group} == {0, 1}
        assert len({r['source_kind'] for r in group}) == 1
        assert len(group) == (4 if group[0]['split'] == 'sanity' else 8)
    assert bank.audit(rows)['unique_prompts'] == 7840


def test_sense_and_role_binding(rows):
    # Question and answer language can differ, never infer a sense from the name.
    aligned = defaultdict(list)
    for row in rows:
        if row['family'] in ('polarity', 'roles'):
            key = row['world'], row['order'], row['kind']
            aligned[key].append(sorted(tuple(t.values()) for t in row['targets']))
        if row['family'] not in bank.CUES:
            continue
        for example, target in zip(row['items'], row['targets'], strict=True):
            q = bank.tokens(example['question'])
            cue, = [w for w in f.SENSES if w in q]
            clauses = [s for s in example['passage'].split('.') if cue in bank.tokens(s)]
            assert len(clauses) == 2
            assert tuple(target.values()) in f.SENSES[cue]
    assert all(left == right for left, right in aligned.values())


def test_replay_and_no_overwrite(tmp_path):
    first, second = tmp_path/'a', tmp_path/'b'
    manifest = bank.export(first)
    assert manifest == bank.export(second)
    assert len(manifest['files']) == 6
    for name, record in manifest['files'].items():
        raw = (first/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record['sha256']
        assert len([json.loads(line) for line in raw.splitlines()]) == record['pairs']
    with pytest.raises(FileExistsError):
        bank.export(first)


def test_recipient_from_order_and_voice(rows):
    for r in rows:
        if r['family'] != 'roles':
            continue
        col = bank.LANGS.index(r['lang'])
        for item in r['items']:
            question = item['question'].casefold()
            facts = [sentence for sentence in item['passage'].split('.') if 'ventana' not in sentence
                     and 'window' not in sentence]
            # A target noun phrase must occur in the question and exactly one transfer.
            matching = []
            for fact in facts:
                parts = bank.tokens(fact)
                for start in range(len(parts)-2):
                    phrase = ' '.join(parts[start:start+3])
                    if parts[start] in ('the', 'la') and re.search(r'\b' + phrase + r'\b', question):
                        matching.append(fact)
            fact, = matching
            names = [w for w in fact.replace(',', '').split() if w in f.NAMES]
            assert len(names) == 2
            inverted = any(t in fact for t in (' received ', ' was handed to ', ' got ',
                                               ' recibió ', ' fue entregada a '))
            assert item['answer'] == names[0 if inverted else 1], (col, item)


def test_broad_questions_cannot_use_passage_alone(rows):
    for row in rows:
        if row['kind'] == 'broad':
            a, b = row['items']
            assert a['passage'] == b['passage'] and a['question'] != b['question']
