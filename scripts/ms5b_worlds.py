"""MS5B synthetic panels, with no model, checkpoint or stored panel inputs.

First six blocks: 64 adjacent matched pairs each. Direct flips the answer;
independent flips a disconnected edge; edge breaks a chain; reconnect rewires
it while preserving role counts; mixed changes the second logical hop's
dimension. Exploratory context replaces a repeated subject by She/Ella after
one antecedent. `answer` remains direct evidence; `transitive` is separate.
Last seven blocks: unpaired familiar calibration, not training-disjoint. Day
is the original 18B context task, unrelated to the pronoun intervention.
"""
from itertools import product
from random import Random

from . import ms5_worlds as base
from .s18_frames import NAMES
from .s18b_ground import grounded


_PAIRS = {
    'direct': base._PAIRS['direct'],
    'independent': base._PAIRS['irrelevant'],
    'edge': base._PAIRS['edge'],
    'reconnect': base._PAIRS['reconnect'],
    'mixed': ('AB BC', 'AB BC'),
    'context': ('AC', 'AC'),
}
_REGRESSION = ('polarity', 'roles', 'combined', 'sense', 'note', 'day', 'action')


def _context(row, pronoun):
    subject = row['facts'][0][1]
    intro = ('do', subject, 'read', '', '', '', '+', 'for fun')
    row['facts'] = (intro, *row['facts'])
    for lang, prefix, ref in [('en', 'will read for fun', 'She'),
                              ('es', 'va a leer por diversión', 'Ella')]:
        comparison = row['passage'][lang]
        if pronoun:
            comparison = ref + comparison[len(subject):]
        row['passage'][lang] = f'{subject} {prefix}. {comparison}'


def _mixed(row, index):
    facts = list(row['facts'])
    pred, *args = facts[index]
    other = {'older': 'heavier', 'younger': 'lighter',
             'heavier': 'older', 'lighter': 'younger'}[pred]
    facts[index] = (other, *args)
    row['facts'] = tuple(facts)
    row['transitive'] = base.infer(facts, row['query'])
    for lang, old, new in [('en', pred, other), ('es', base._ES[pred], base._ES[other])]:
        lines = row['passage'][lang].split('. ')
        lines[index] = lines[index].replace(old, new)
        row['passage'][lang] = '. '.join(lines)


def _comparisons(rng, used, family, pair):
    roles = sorted(set(''.join(pair)) - {' '})
    flags = (False, True)
    conditions = list(product(('older', 'heavier'), flags, flags, flags, range(4)))
    rng.shuffle(conditions)
    for q, swap, inverse, reverse, position in conditions:
        while True:
            people = rng.sample(NAMES, len(roles))
            group = 'people:' + '|'.join(sorted(people))
            if group not in used:
                used.add(group)
                break
        names = dict(zip(roles, people))
        order = list(range(len(pair[0].split())))
        if len(order) == 3:
            shift = (position // 2 + swap + inverse - reverse + (q == 'older')) % 3
            order = order[shift:] + order[:shift]
        if position % 2:
            order.reverse()
        for side, edges in enumerate(pair):
            row = base._row(family, names, edges.split(), order, q, swap, inverse, reverse)
            if family == 'context':
                _context(row, side)
            if family == 'mixed' and side:
                # Reversing the chain makes AB the second hop, regardless of prose order.
                _mixed(row, order.index(0 if reverse else 1))
            yield row


def panels():
    """Return insertion-ordered blocks of 128 bilingual rows, excluding MS5A groups."""
    rng = Random(19002)
    excluded = {row['group'] for row in base.worlds()}
    used = excluded.copy()
    blocks = {key: list(_comparisons(rng, used, key, pair)) for key, pair in _PAIRS.items()}
    blocks.update({key: [] for key in _REGRESSION})
    seen = {key: set() for key in _REGRESSION}
    for step in range(190020, 191020):
        for row in grounded(step):
            key = 'day' if row['family'] == 'context' else row['family']
            if key not in seen or len(blocks[key]) == 128 or row['group'] in excluded:
                continue
            prompts = {(lang, row['passage'][lang], row['question'][lang]) for lang in ('en', 'es')}
            if seen[key].isdisjoint(prompts):
                seen[key].update(prompts)
                blocks[key].append(row)
        if all(len(blocks[key]) == 128 for key in _REGRESSION):
            return blocks
    raise RuntimeError('insufficient distinct calibration prompts')
