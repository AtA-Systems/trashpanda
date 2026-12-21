from itertools import product
import json

import pytest
import numpy as np

from scripts.s18y_report import (DIAG, KINDS, LANGS, PANELS, SEEDS, TASKS,
                                 VERSIONS, contrast, summary)

pytestmark = pytest.mark.acceptance


def test_primary_excludes_unchanged_families():
    d = np.ones((3,2,5,32))
    d[:,:,2:] = 0
    result = contrast(d,d)
    assert result['five_family']==.4 and result['difference']==0
    assert not result['meets_rule']
    assert not contrast(1-d, d-1)['meets_rule']


def test_summary(tmp_path):
    for lang,seed,arm in product(LANGS,SEEDS,VERSIONS):
        obj = {}
        for name,panels,kinds in [('main',PANELS,KINDS),('diag',DIAG,('bag',))]:
            keys = list(product(TASKS[lang],range(32),panels,kinds))
            score = [arm=='A4' and p=='UH' and k=='bag' and i%2==0 for _,i,p,k in keys]
            obj[name] = dict(keys=keys,pairs={'passage':score})
        (tmp_path/f'{seed}-{lang}-{arm}.json').write_text(json.dumps(obj))
    s = summary(tmp_path)
    assert s['primary']['difference']==.5 and s['primary']['meets_rule']
    assert s['contrasts']['interaction']['difference']==.5
    assert s['cells']['A4']['diag-BH-bag']['passage']['mean']==0
    assert len(s['hashes'])==36
