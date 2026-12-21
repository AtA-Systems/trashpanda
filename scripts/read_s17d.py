"""Offline 17D reading demo. Supply a verified local export or a trusted load(key)."""
import argparse
from functools import lru_cache
import pickle
import sys
import unicodedata

import torch

import s17d_model as model
import s17d_text as text
from s17vc_text import COLORS, OBJECTS, ROOMS


HELP = '''Use three period-ended statements in one language and one location question.
English forms: The red cup is in the kitchen. (or: is located in)
Where is the red cup? / Which room is the red cup in?
Spanish forms: La taza roja está en la cocina. (or: se encuentra en)
¿Dónde está la taza roja? / ¿En qué habitación está la taza roja?
Use the controlled vocabulary. Syntax checks do not verify meaning; predictions
(including missing or conflicting information) can be wrong.'''


@lru_cache(maxsize=2)
def _grammar(lang):
    # Surface membership only. No labels, fact lookup or query-to-passage comparison.
    if lang == 'en':
        subjects = {f'the {color} {noun}' for noun, _, _ in OBJECTS for color, _, _ in COLORS}
        verbs = ('is in', 'is located in')
        rooms = [en for en, _ in ROOMS]
        questions = ('where is {}', 'which room is {} in')
    else:
        subjects = {f'el {noun} {m}' if gender == 'm' else f'la {noun} {f}'
                    for _, noun, gender in OBJECTS for _, m, f in COLORS}
        verbs = ('está en', 'se encuentra en')
        rooms = [es for _, es in ROOMS]
        questions = ('dónde está {}', 'en qué habitación está {}')
    return ({f'{s} {v} {r}' for s in subjects for v in verbs for r in rooms},
            {q.format(s) for s in subjects for q in questions})


def _normalize(value):
    return ' '.join(unicodedata.normalize('NFC', value).casefold().split())


def _tokens(passage, question, lang):
    if lang not in ('en', 'es'):
        raise ValueError('Please choose en or es for the input.')
    try:
        tokens = text.raw_tokens(passage, question, lang)
    except ValueError:
        raise ValueError('Please check the vocabulary, length and punctuation.\n' + HELP) from None
    statements, questions = _grammar(lang)
    q = question.strip().removesuffix('?')
    if lang == 'es':
        q = q.removeprefix('¿')
    rows = passage.strip().removesuffix('.').split('.')
    if _normalize(q) not in questions or not all(_normalize(row) in statements for row in rows):
        raise ValueError('Please use the supported sentence and question forms.\n' + HELP)
    return tokens


class Reader:
    """Use a fixed start, never select weights based on the passage or prediction."""

    def __init__(self, load, start=0):
        if type(start) is not int or start not in (0, 1, 2):
            raise ValueError('Please choose start 0, 1 or 2.')
        self.models = {}
        for index, module in enumerate(model.MODULES):
            net = model.make(module, 1704000 + 10 * start + index, 'cpu')
            net.load_state_dict(load(f'{start}-{module}'), strict=True)
            self.models[module] = net.eval()

    @torch.inference_mode()
    def read(self, passage, question, lang):
        tokens = _tokens(passage, question, lang)
        encoded = self.models[f'enc_{lang}'].encode(tokens)
        logits = self.models['core'](encoded)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite core prediction.')
        return model.answer_wire(logits.argmax(-1))

    @torch.inference_mode()
    def decode(self, wire, output='both'):
        if output not in ('en', 'es', 'both'):
            raise ValueError('Please choose en, es or both for the output.')
        answers = {}
        for lang in (('en', 'es') if output == 'both' else (output,)):
            result, = self.models[f'dec_{lang}'].decode(wire)
            if result.exhausted:
                raise ValueError(f'{lang}: decoder did not reach EOS.')
            if not result.text.strip() or '<unk>' in result.text.split():
                raise ValueError(f'{lang}: empty or unknown decoder output.')
            answers[lang] = result.text
        return answers

    def ask(self, passage, question, lang, output='both'):
        return self.decode(self.read(passage, question, lang), output)


def _prompt(label):
    print(label, end='', flush=True)
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.strip()


def _show(answers):
    for lang, answer in answers.items():
        print(f'{lang.upper()}: {answer}')


def run(load, start=0):
    """Interactive stdin session. The caller verifies each fit before returning its state dict."""
    reader = Reader(load, start)
    print(HELP)
    while True:
        try:
            lang = _prompt('Input language (en/es, blank to quit): ').lower()
            if not lang:
                return
            if lang not in ('en', 'es'):
                print('Please choose en or es.')
                continue
            passage = _prompt('Passage: ')
            question = _prompt('Question: ')
            output = _prompt('Output (en/es/both) [both]: ').lower() or 'both'
            _show(reader.ask(passage, question, lang, output))
        except (EOFError, KeyboardInterrupt):
            print()
            return
        except (ValueError, FloatingPointError) as exc:
            print(exc, file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('export', help='Verified local torch file mapping fit keys to state dicts')
    parser.add_argument('--start', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--lang', choices=('en', 'es'))
    parser.add_argument('--passage')
    parser.add_argument('--question')
    parser.add_argument('--output', choices=('en', 'es', 'both'))
    args = parser.parse_args(argv)
    single = any(x is not None for x in (args.lang, args.passage, args.question, args.output))
    if single and not (args.lang and args.passage and args.question):
        parser.error('For one prediction supply --lang, --passage and --question together.')
    try:
        states = torch.load(args.export, map_location='cpu', weights_only=True)
        if not isinstance(states, dict):
            parser.error('Expected a dictionary of fit state dictionaries.')
        if not single:
            return run(states.__getitem__, args.start)
        reader = Reader(states.__getitem__, args.start)
        _show(reader.ask(args.passage, args.question, args.lang, args.output or 'both'))
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, RuntimeError,
            ValueError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
