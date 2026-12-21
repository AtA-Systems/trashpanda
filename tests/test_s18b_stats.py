import json
from itertools import product

import pytest

from scripts.s18b_stats import summarize

pytestmark = pytest.mark.unit


def bank():
    for arm, seed, src, dst, family, kind, world, order in product(
        ('model', 'bag', 'position', 'question'), (3, 7, 9), ('en', 'es'), ('en', 'es'),
        range(5), ('bag', 'stable', 'broad'), range(2), range(2),
    ):
        hit = {'model': world == 0, 'bag': world == 0,
               'position': world == 1, 'question': False}[arm]
        if kind == 'stable':
            hit = seed == 3 or family == 0
        if kind == 'broad':
            hit = src == dst
        yield dict(arm=arm, seed=seed, src=src, dst=dst, family=str(family), kind=kind,
                   world=f'{family}-{world}', id=f'{src}-{family}-{world}-{kind}-{order}',
                   correct=[True, hit])


def test_summary():
    result = summarize(list(bank()))
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    model = result['model']
    assert set(model) == {'en-en', 'en-es', 'es-en', 'es-es'}
    for route, kinds in model.items():
        assert kinds['broad']['pair'] == float(route[:2] == route[3:])
        stable = kinds['stable']
        assert stable['pair'] == pytest.approx(7 / 15)
        assert stable['member'] == pytest.approx(11 / 15)
        assert stable['starts'] == {'3': 1., '7': .2, '9': .2}
        assert stable['families'] == {str(i): 1 / 3 if i else 1. for i in range(5)}
        assert 'interval' not in stable and 'interval' not in kinds['broad']


def test_paired_world_bootstrap():
    rows = list(bank())
    result = summarize(rows)
    assert result == summarize(rows[::-1])
    for route, kinds in result['model'].items():
        # Ten independent world draws, not 60 independent order/start draws.
        bag = kinds['bag']
        assert bag['interval'] == pytest.approx([.2, .8])
        # Model ties bag on every draw, but position wins when bag is below .5.
        assert bag['advantage_interval'] == pytest.approx([-.6, 0.])
        assert bag == result['bag'][route]['bag']
