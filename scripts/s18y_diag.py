"""18Y matched fact probes, in F, L, S, B order. No panel dependencies.

Each row below gives the query, one reserved assertion adverb and two
(familiar, reordered) pairs. The bar marks insertion immediately within
or beside the predicate, not a new fact, referent or sense cue. Keep the
same adverb for both polarities/senses. S preserves even the fact word bag.

This tests robustness to an unfamiliar modifier, not understanding of new
content words. Emphasis, length and subword costs can change. Fronting can
sound marked in isolation (especially English predicate fronting); novelty
is of the full ordering, not necessarily every constituent or construction.
"""

NOVEL = {
    'en': {'certainly', 'indeed', 'definitely', 'unquestionably', 'undoubtedly'},
    'es': {'ciertamente', 'efectivamente', 'indudablemente', 'claramente', 'indiscutiblemente'},
}


def _cross(query, word, positive, alternate=('', '')):
    def render(text, lexical):
        return text.replace('|', word + ' ' if lexical else '')

    return [(render(positive[i], lex), render(alternate[i], lex), query)
            for i in (0, 1) for lex in (False, True)]


FRAMES = {
    ('at', 'en'): _cross(
        '[p:where] is the [c:{c}] [t:{t}]?', 'certainly',
        ('the [c:{c}] [t:{t}] |[p:is] in [l:{l}].',
         'in [l:{l}], the [c:{c}] [t:{t}] |[p:is].'),
        ('the [c:{c}] [t:{t}] |[p:is] [n:not] in [l:{l}].',
         'in [l:{l}], the [c:{c}] [t:{t}] |[p:is] [n:not].')),
    ('give', 'en'): _cross(
        '[p:who] received the [c:{c}] [t:{t}]?', 'indeed',
        ('[a:{a}] |[p:gave] the [c:{c}] [t:{t}] to [r:{r}].',
         'the [c:{c}] [t:{t}], [a:{a}] |[p:gave] to [r:{r}].')),
    ('study', 'en'): _cross(
        '[p:where] will [a:{a}] study?', 'definitely',
        ('[a:{a}] |will [p:study] in [l:{l}].',
         '[p:study] in [l:{l}], [a:{a}] |will.'),
        ('[a:{a}] |will [n:not] [p:study] in [l:{l}].',
         '[p:study] in [l:{l}], [a:{a}] |will [n:not].')),
    ('book', 'en'): _cross(
        '[p:What] does book mean for [a:{a}]?', 'unquestionably',
        ('[a:{a}] will |[pv:book] a flight.',
         'a flight, [a:{a}] will |[pv:book].'),
        ('[a:{a}] will |read a [pv:book].',
         'a [pv:book], [a:{a}] will |read.')),
    ('study-noun', 'en'): _cross(
        '[p:What] does study mean for [a:{a}]?', 'undoubtedly',
        ('[a:{a}] |works at a desk in her [pv:study].',
         'in her [pv:study], [a:{a}] |works at a desk.'),
        ('[a:{a}] |works on a [pv:study] of sleep.',
         'on a [pv:study] of sleep, [a:{a}] |works.')),
    ('at', 'es'): _cross(
        '¿[p:dónde] está la [t:{t}] [c:{c}]?', 'ciertamente',
        ('la [t:{t}] [c:{c}] |[p:está] en [l:{l}].',
         '|[p:está] en [l:{l}] la [t:{t}] [c:{c}].'),
        ('la [t:{t}] [c:{c}] |[n:no] [p:está] en [l:{l}].',
         '|[n:no] [p:está] en [l:{l}] la [t:{t}] [c:{c}].')),
    ('give', 'es'): _cross(
        '¿[p:quién] recibió la [t:{t}] [c:{c}]?', 'efectivamente',
        ('[a:{a}] |le [p:dio] la [t:{t}] [c:{c}] a [r:{r}].',
         '[a:{a}] |le [p:dio] a [r:{r}] la [t:{t}] [c:{c}].')),
    ('cook', 'es'): _cross(
        '¿[p:dónde] cocina [a:{a}]?', 'indudablemente',
        ('[a:{a}] |[p:cocina] en [l:{l}].',
         'en [l:{l}], [a:{a}] |[p:cocina].'),
        ('[a:{a}] |[n:no] [p:cocina] en [l:{l}].',
         'en [l:{l}], [a:{a}] |[n:no] [p:cocina].')),
    ('cocina', 'es'): _cross(
        '¿[p:Qué] significa cocina para [a:{a}]?', 'claramente',
        ('[a:{a}] |[pv:cocina] arroz.',
         '|[pv:cocina] arroz [a:{a}].'),
        ('[a:{a}] |limpia el suelo de la [pv:cocina].',
         '|limpia el suelo de la [pv:cocina] [a:{a}].')),
    ('banco', 'es'): _cross(
        '¿[p:Qué] significa banco para [a:{a}]?', 'indiscutiblemente',
        ('[a:{a}] |se sienta en un [pv:banco] del parque.',
         'en un [pv:banco] del parque |se sienta [a:{a}].'),
        ('[a:{a}] |guarda dinero en el [pv:banco].',
         'en el [pv:banco] |guarda dinero [a:{a}].')),
}
