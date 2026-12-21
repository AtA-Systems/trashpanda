"""Template-only checks: no panels, generated examples or model outputs."""
from collections import Counter
from importlib import import_module
from importlib.util import find_spec
import re
import unicodedata

import pytest

from scripts.s18x_train1 import FRAMES as T1
from scripts.s18x_train2 import FRAMES as T2
from scripts.s18y_diag import FRAMES, NOVEL

pytestmark = pytest.mark.unit


# Only these two review edits affect first frames. Import training sources
# directly: the combined review module also imports held material.
TRAIN = T1 | T2


def first(key):
    return tuple(s.replace('works in her ', 'works at a desk in her ')
                 .replace('limpia la [pv:cocina]', 'limpia el suelo de la [pv:cocina]')
                 for s in TRAIN[key][0])


def words(text):
    text = re.sub(r'\[\w+:([^\]]+)\]', r'\1', text)
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold())


def test_reserved_words_excluded_from_training():
    reserved = set.union(*NOVEL.values())
    assert all(words(w) == [w] for w in reserved)
    sources = [TRAIN]
    for name in ('scripts.s18y_train1', 'scripts.s18y_train2'):
        if find_spec(name) is not None:  # Also runnable before expansion lands.
            sources.append(import_module(name).FRAMES)
    for source in sources:
        for key, frames in source.items():
            for frame in frames:
                for text in frame:
                    assert not reserved.intersection(words(text)), (key, text)


def test_matched_cross():
    assert FRAMES.keys() == TRAIN.keys()
    assert Counter(lang for _, lang in FRAMES) == {'en': 5, 'es': 5}
    used = {'en': set(), 'es': set()}
    for key, (f, l, s, b) in FRAMES.items():
        task, lang = key
        assert f == first(key)
        assert f[2] == l[2] == s[2] == b[2]
        added = set()
        for i in (0, 1):
            if task == 'give' and i == 1:
                assert f[i] == l[i] == s[i] == b[i] == ''
                continue
            # Preserve every role, annotated span, and familiar word; change
            # actual order, not just punctuation or the query.
            assert Counter(re.findall(r'\[[^\]]+\]|\w+', f[i])) == Counter(
                re.findall(r'\[[^\]]+\]|\w+', s[i]))
            assert words(s[i]) not in [words(row[i]) for row in TRAIN[key]]
            for base, changed in ((f[i], l[i]), (s[i], b[i])):
                word, = NOVEL[lang].intersection(words(changed))
                assert changed.replace(word + ' ', '', 1) == base
                added.add(word)
        assert len(added) == 1
        used[lang].update(added)
    assert used == NOVEL
