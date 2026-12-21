"""Editorial changes following two independent AI frame audits; no human labels."""
from .s18x_train1 import FRAMES as T1
from .s18x_train2 import FRAMES as T2
from .s18x_held1 import FRAMES as H1
from .s18x_held2 import FRAMES as H2


def corrected(frames):
    edits = [('Only [a:', '[a:'), ('works in her ', 'works at a desk in her '),
             ('limpia la [pv:cocina]', 'limpia el suelo de la [pv:cocina]'),
             ('is [n:not] [p:found]', 'is [n:not] [p:located]'), ('[p:found]', '[p:located]'),
             ('¿para [p:quién] fue', '¿a [p:quién] se entregó'),
             ('fue para [p:quién]', 'la recibió [p:quién]')]
    def edit(text):
        for old,new in edits:
            text=text.replace(old,new)
        return text
    return {key:[tuple(map(edit,t)) for t in group] for key,group in frames.items()}


TRAIN = corrected(T1|T2)
HELD = corrected(H1|H2)
x='the [c:{c}] [t:{t}]'
y='la [t:{t}] [c:{c}]'
a='[a:{a}]'
l='[l:{l}]'
loc=HELD['at','en']
loc[1]=(f'{x} [p:lies] in {l}.', f'{x} does [n:not] [p:lie] in {l}.', f'[p:where] does {x} lie?')
loc[6]=(f'{x} is [p:located] inside {l}.', f'{x} is [n:not] [p:located] inside {l}.', f'[p:where] is {x} located?')
loc[7]=(f'inside {l} [p:is] {x}.', f'inside {l} there [p:is] [n:no] [c:{{c}}] [t:{{t}}].', f'which room [p:contains] {x}?')
loc=HELD['at','es']
loc[5]=(f'en {l} [p:está] ahora {y}.', f'en {l} [n:no] [p:está] ahora {y}.', f'¿[p:dónde] está ahora {y}?')
loc[7]=(f'{y} [p:está] en {l} en este momento.',f'{y} [n:no] [p:está] en {l} en este momento.', f'¿[p:dónde] está {y} en este momento?')
loc[1]=(f'{y} [p:se halla] en {l}.', f'{y} [n:no] [p:se halla] en {l}.', f'¿en qué lugar [p:se halla] {y}?')
act=HELD['study','en']
act[5]=(f'for this session, {a} will [p:study] in {l}.', f'for this session, {a} will [n:not] [p:study] in {l}.', f'[p:where] will {a} study for this session?')
act[6]=(f'{a} will [p:study] inside {l}.',f'{a} will [n:not] [p:study] inside {l}.', f'inside which room will {a} [p:study]?')
act=HELD['cook','es']
act[6]=(f'{a} [p:cocinará] en {l} esta vez.',f'{a} [n:no] [p:cocinará] en {l} esta vez.',f'¿[p:dónde] cocinará {a} esta vez?')
# Today's upcoming session is the only time interval. Preserve facts but avoid
# feeding already-seen passage templates as a novel English activity frame.
act=HELD['study','en']
act[0]=(f'in {l}, {a} will be [p:studying].',f'in {l}, {a} will [n:not] be [p:studying].',f'in which room will {a} be [p:studying]?')
act[1]=(f'{a} is going to [p:study] inside {l}.',f'{a} is [n:not] going to [p:study] inside {l}.',f'which room is {a} going to [p:study] in?')
act[2]=(f'today {a} will [p:study] in {l}.',act[2][1],f'today, [p:where] will {a} study?')
act[3]=(f'{l} is the room where {a} will [p:study].',f'{l} is [n:not] the room where {a} will [p:study].', f'which room is the one where {a} will [p:study]?')
