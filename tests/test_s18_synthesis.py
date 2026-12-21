import json
from collections import Counter

import pytest
from scripts import s18_synthesis as gen

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('lang', ['en','es'])
def test_bank_and_prompt(lang):
    bank = gen.specs(lang)
    assert len(bank) == 10 and set(Counter(x.family for x in bank).values()) == {2}
    assert all(len(set(x.answers)) == 2 for x in bank)
    tasks = json.loads(gen.prompt(lang).split('Tasks:\n')[1])
    assert len(tasks) == len(bank) and all('answers' not in task for task in tasks)
    assert set(gen.schema()['properties']['rows']['items']['required']) == {'id','passage','question'}


def test_counterfactual_roles():
    row = dict(id=2,passage='[A] handed [B] the key.',question='Who received it?')
    result = gen.validate('en',{'rows':[row]})
    pair, = result['candidates']
    assert pair['passages'] == ['Ana handed Eva the key.', 'Eva handed Ana the key.']
    assert pair['answers'] == ['Eva','Ana']
    assert len(result['rejected']) == 9
    assert not gen.validate('en',{'rows':[row,row]})['candidates']


def test_spanish_and_failure_modes():
    row = dict(id=4,passage='[A] cocina arroz y [B] limpia la cocina.',question='¿Qué significa cocina para Ana?')
    assert gen.validate('es',{'rows':[row]})['candidates'][0]['answers'] == ['prepara comida','habitación']
    for mutation in [dict(question='¿Qué hace [A]?'),dict(question='¿Qué hace?'),
                     dict(passage='[A] cocina. [B] lee.'),dict(passage='[A] cocina, [A] cocina.'),
                     dict(passage='[A] cocina. [B] cocina con Eva.'),dict(answer='x')]:
        assert 4 in gen.validate('es',{'rows':[row | mutation]})['rejected']
    with pytest.raises(ValueError):
        gen.validate('es',{'rows':[row | dict(id=True)]})


def test_screen_is_not_an_oracle():
    # Wrong direction is structurally valid; a separate semantic audit is mandatory.
    row = dict(id=2,passage='[B] handed [A] the key.',question='Who received it?')
    assert gen.validate('en',{'rows':[row]})['candidates']


def test_spanish_introductory_clause_and_word_boundaries():
    row = dict(id=4, passage='Mañana [A] cocina y [B] limpia la cocina.',
               question='En la frase sobre Ana, ¿qué significa «cocina»?')
    assert gen.validate('es', {'rows':[row]})['candidates']
    for bad in (None, {}, {'rows':[None]}, {'rows':None}):
        with pytest.raises(ValueError):
            gen.validate('es', bad)


@pytest.mark.parametrize('lang,question,frames', [
    ('en', 'Where is the red cup?', ['The red cup is in [A], not in [B].',
                                      'The red cup is not in [B] but in [A].']),
    ('es', '¿Dónde está la taza roja?', ['La taza roja está en [A], no en [B].',
                                         'La taza roja no está en [B] sino en [A].']),
])
def test_first_room_shortcut_needs_both_orders(lang, question, frames):
    spec = gen.specs(lang)[0]
    hits = []
    for frame in frames:
        item = gen.pair(lang, spec, dict(id=0, passage=frame, question=question))
        hits.append(all(min(spec.entities, key=p.index) == gold
                        for p, gold in zip(item['passages'], item['answers'], strict=True)))
    assert hits == [True, False]
