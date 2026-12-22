"""CPU-only audit of the simultaneous T4 benchmark, not a GPU rerun."""
from pathlib import Path
import gzip
import json

from scripts import ms5ew2_verify as verify


RAW = Path('reports/cognition/ms5ew2.json.gz')
COUNTS = Path('reports/cognition/ms5ew2.json')


def test_published_reduction():
    result = verify.verify(RAW)
    assert (json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode()==COUNTS.read_bytes()
    assert result['plan']=='5f98b2cd63255dfbd2b79db2bb3f05d9fb0b9b80677c5e060bc09668d6eb5c91'
    assert result['requests']==2363094 and result['physical']==4732800


def test_all_stream_intervals_and_counts():
    data = json.loads(gzip.decompress(RAW.read_bytes()))
    info = data['summary']
    assert len(info['lanes'])==12
    for key,lane in info['lanes'].items():
        assert 0<=lane['start_ms']<lane['stop_ms']
        assert len(lane['samples_ms'])==14
        assert len(bytes.fromhex(data['outputs'][key]))==13581*2*39
    t = max(s['start_ms'] for s in info['lanes'].values())
    end = min(s['stop_ms'] for s in info['lanes'].values())
    assert (end-t)/1000==json.loads(COUNTS.read_bytes())['common_seconds']
