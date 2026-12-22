"""Archive-level checks for W1. Never construct or call a model."""
import gzip
import json
from pathlib import Path

from scripts import ms5ew_verify as verify


ROOT = Path('reports/cognition')
RAW = ROOT/'ms5ew1.json.gz'
COUNTS = ROOT/'ms5ew1.json'


def test_reduction():
    result = verify.replay(RAW)
    assert result['freeze']=='bfa7f01fdc59c88ed3cb41aaeab1ee127698880c4995bcb3b35de0f9e8ef71fa'
    assert (json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode()==COUNTS.read_bytes()


def test_no_hidden_version_or_driver_effect_on_decisions():
    archive = json.loads(gzip.decompress(RAW.read_bytes()))
    rows = list(verify.s.schedule())
    for cell in archive['raw'].values():
        observed = {}
        for stream in cell['runs'].values():
            for family,part in verify.run.panels(rows):
                for request,(trace,proposals) in zip(part,stream[family]['observations'],strict=True):
                    states = [None]+[tuple(sorted(r.items())) for r in trace['responses']]
                    for state,action in zip(states,proposals,strict=True):
                        key = request.grid,state
                        assert observed.setdefault(key,action)==action
