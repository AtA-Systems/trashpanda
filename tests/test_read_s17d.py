"""Synthetic strings and stub networks only; no study inputs or fitted weights."""
import io
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytestmark = pytest.mark.acceptance

torch = pytest.importorskip('torch')
with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    import read_s17d as demo
    from trashpanda.cognition.interfaces import Decoded


EN = ('The red cup is in the kitchen. The blue glass is in the garage. '
      'The green book is in the bedroom.', 'Where is the red cup?', 'en')
ES = ('La taza roja está en la cocina. El vaso azul está en el garaje. '
      'El libro verde está en el dormitorio.', '¿Dónde está la taza roja?', 'es')


@pytest.fixture
def nets(monkeypatch):
    models = {name: Mock() for name in demo.model.MODULES}
    for net in models.values():
        net.eval.return_value = net
    models['core'].return_value = torch.arange(10.).unsqueeze(0)
    for lang in ('en', 'es'):
        models['dec_' + lang].decode.return_value = [Decoded(f'generated-{lang}')]
    monkeypatch.setattr(demo.model, 'make', lambda name, seed, device: models[name])
    return models


def test_raw_only_one_pass_no_oracle(nets, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Unexpected structured or oracle access')

    for module, names in [
        (demo.model, ('rule', 'fields')),
        (demo.text, ('surface', 'input_tokens', 'answer', 'answer_tokens')),
    ]:
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    raw = Mock(wraps=demo.text.raw_tokens)
    monkeypatch.setattr(demo.text, 'raw_tokens', raw)
    wire = Mock(return_value=object())
    monkeypatch.setattr(demo.model, 'answer_wire', wire)
    load = Mock(return_value={})
    reader = demo.Reader(load)
    assert [c.args[0] for c in load.call_args_list] == [f'0-{m}' for m in demo.model.MODULES]
    assert reader.ask(*EN) == {'en': 'generated-en', 'es': 'generated-es'}
    raw.assert_called_once_with(*EN)
    nets['enc_en'].encode.assert_called_once()
    nets['enc_es'].encode.assert_not_called()
    nets['core'].assert_called_once_with(nets['enc_en'].encode.return_value)
    wire.assert_called_once()
    assert wire.call_args.args[0].tolist() == [9]  # even when inconsistent with the text
    for lang in ('en', 'es'):
        nets['dec_' + lang].decode.assert_called_once_with(wire.return_value)


def test_missing_subject_is_not_a_syntax_error(nets):
    reader = demo.Reader(lambda key: {}, start=2)
    assert reader.ask(ES[0], '¿Dónde está el libro rojo?', 'es', 'en') == {'en': 'generated-en'}
    nets['enc_es'].encode.assert_called_once()
    nets['dec_es'].decode.assert_not_called()


@pytest.mark.parametrize('passage, question', [
    (EN[0].replace('cup', 'unlisted'), EN[1]), (EN[0], 'Where cup is the red?'),
    (EN[0].replace('red cup', 'cup red'), EN[1]), ('The red cup is in the kitchen.', EN[1]),
])
def test_reject_before_inference(nets, passage, question):
    with pytest.raises(ValueError, match='Please'):
        demo.Reader(lambda key: {}).ask(passage, question, 'en')
    nets['enc_en'].encode.assert_not_called()
    nets['core'].assert_not_called()


@pytest.mark.parametrize('result', [Decoded('partial', True), Decoded(''), Decoded('<unk>')])
def test_no_fallback(nets, result):
    nets['dec_en'].decode.return_value = [result]
    with pytest.raises(ValueError):
        demo.Reader(lambda key: {}).ask(*EN)


def test_interactive(nets, monkeypatch, capsys):
    monkeypatch.setattr('sys.stdin', io.StringIO(f'es\n{ES[0]}\n{ES[1]}\nen\n'))
    demo.run(lambda key: {})
    out = capsys.readouterr().out
    assert 'EN: generated-en' in out and 'generated-es' not in out
    assert ES[0] not in out


def test_single_command(nets, monkeypatch, capsys):
    load = Mock(return_value={f'1-{name}': {} for name in nets})
    monkeypatch.setattr(torch, 'load', load)
    demo.main(['local.pt', '--start', '1', '--lang', 'en', '--passage', EN[0],
               '--question', EN[1], '--output', 'es'])
    load.assert_called_once_with('local.pt', map_location='cpu', weights_only=True)
    assert capsys.readouterr().out == 'ES: generated-es\n'
