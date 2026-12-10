import json
import socket
import time

import pytest

from trashpanda.cli import main
from trashpanda.cognition.config import STAGES
from trashpanda.provenance import verify_bundle


@pytest.mark.acceptance
def test_offline_cli_lifecycle(tmp_path, monkeypatch):
    start = time.monotonic()
    def no_network(*args, **kwargs):
        raise AssertionError('unexpected networking')
    monkeypatch.setattr(socket, 'create_connection', no_network)
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    recipe = 'latent-core-tiny'
    data, run, bundle, report = (tmp_path / name for name in ('data', 'run', 'bundle', 'report'))
    def cli(*args, expected=0):
        assert main(['cognition', *map(str, args)]) == expected
    cli('show-config', '--recipe', recipe)
    cli('prepare', '--recipe', recipe, '--output', data)
    cli('train', '--recipe', recipe, '--data', data, '--output', run, '--max-updates', 2)
    middle = run / 'boundary-00-00002'
    cli('train', '--resume', middle, '--recipe', recipe, expected=2)
    cli('train', '--resume', middle)
    complete = run / f'boundary-{len(STAGES):02d}-00000'
    cli('evaluate', '--checkpoint', complete, '--data', data, '--output', report, '--split', 'test')
    assert json.loads((report / 'report.json').read_bytes())['evidence'] == 'execution_only'
    cli('export', '--checkpoint', complete, '--output', bundle, '--include-synthetic-memory')
    bundle = bundle.rename(tmp_path / 'relocated')
    assert main(['provenance', 'verify', str(bundle)]) == 0
    digest = verify_bundle(bundle).artifact_id
    request = tmp_path / 'episodes.jsonl'
    output = tmp_path / 'answers.jsonl'
    memory = tmp_path / 'memory'
    common = dict(session_id='session', input_language='en', output_language='en')
    rows = [dict(common, episode_id='observe', as_of=1, text='observe key e0 value v2'),
            dict(common, episode_id='later', as_of=2, text='recall key e0')]
    def write(rows):
        request.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write(rows)
    base = ['run', '--bundle', bundle, '--input', request, '--output', output, '--depth', 2]
    cli(*base, '--memory', memory)
    first = output.read_bytes()
    assert [json.loads(line)['iterations'] for line in first.splitlines()] == [2, 2]
    cli(*base, '--memory', memory)
    assert output.read_bytes() == first
    cli(*base, '--swap', 'core')
    assert verify_bundle(bundle).artifact_id == digest
    write([dict(rows[1], input_language='es', text='recuerda clave e0')])
    cli(*base, '--swap', 'encoder', expected=2)
    write([dict(rows[1], answer='v2')])
    cli(*base, expected=2)
    assert time.monotonic() - start < 300
