"""18X exploratory synthetic-only world schedule and annotated rendering."""
from collections import Counter
from functools import lru_cache
from random import Random
import re

from .s18_frames import NAMES, SENSES
from .s18b_data import _ES, _CLUES, _CONTEXT, _event, resolve
from .s18b2_alloc import WORDS, edges, old_worlds, pilot_worlds, capacity
from .s18b2_pilot import pair
from .s18b_prepare import LANGS, source

TASKS = {'en':('at','give','book','study-noun','study'),
         'es':('at','give','cocina','banco','cook')}
AUX = ('comparison','action','note','context','status')
ROLES = 'patcrlnv'


def allocation(pack):
    old = old_worlds(pack)
    pools = {}
    proof = capacity(old,pilot_worlds(old),allocation=pools)
    for task,(chosen,witness,candidates) in pools.items():
        rng = Random('18x:train:'+task)
        rng.shuffle(candidates)
        used = set(witness)
        deck = witness+[w for w in candidates if w not in used]
        deck = (deck*(1+3000//len(deck)))[:3000]
        rng.shuffle(deck)
        support = Counter(e for w in set(deck) for e in edges(w))
        for key, group in chosen.items():
            for w in group:
                if w in used or any((support[e]<5 if key.endswith('S') else support[e]!=0) for e in edges(w)):
                    raise ValueError('allocation failed')
        pools[task] = chosen,deck
        proof[task]['train_distinct'] = len(set(deck))
    return pools,proof


def auxiliary(kind,i,lang,side):
    r = Random(f'18x:{kind}:{i}')
    a,b = r.sample(NAMES,2)
    es = lang=='es'
    if kind=='comparison':
        pred = ('older','younger','heavier','lighter')[i%4]
        question = pred if (i//4)%2 else ('younger','older','lighter','heavier')[i%4]
        if side:
            a,b=b,a
        labels = dict(older='es mayor',younger='es menor',heavier='pesa más',lighter='pesa menos')
        fact = _event(pred,a,recipient=b,polarity='+')
        text = f'[a:{a}] [p:{labels[pred]}] que [r:{b}].' if es else f'[a:{a}] is [p:{pred}] than [r:{b}].'
        x,y = sorted((a,b),reverse=bool((i//8)%2))
        q = _event(question,x,recipient=y)
        ask = (f'¿Quién [p:{labels[question]}], [a:{x}] o [r:{y}]?' if es else
               f'Who is [p:{question}], [a:{x}] or [r:{y}]?')
        return [(fact,text)],(q,ask)
    facts=[]
    for j,person in enumerate((a,b)):
        k = j^side
        if kind=='action':
            verb = ('read','draw')[k]
            reason = ('for fun','for practice')[k^(i%2)]
            fact = _event('do',person,verb,polarity='+',value=reason)
            text = (f'[a:{person}] [p:va a] [t:{_ES[verb]}] [v:{_ES[reason]}].' if es else
                    f'[a:{person}] [p:will] [t:{verb}] [v:{reason}].')
        else:
            word = ('watch','bank','vino','vela')[i%4]
            gloss = SENSES[word][k][0]
            if kind=='context':
                day = ('Monday','Tuesday')[k^((i//8)%2)]
                fact = _event(kind,person,day,polarity='+',value=gloss)
                text = ('El ' if es else 'On ')+'[pt:'+((('lunes','martes')[k^((i//8)%2)]) if es else day)+f'], [a:{person}] [v:{_CONTEXT[word][k][int(es)]}].'
            else:
                fact = _event(kind,person,polarity='+',value=gloss)
                text = f'[a:{person}] '+('escribió una [p:pista]' if es else 'wrote a [p:clue]')+f': [v:{_CLUES[word][k][int(es)]}].'
        facts.append((fact,text))
    if kind=='action':
        q=_event(('action','reason','both')[i%3],a)
        ask=((f'¿[p:Qué] hará [a:{a}]?',f'¿[p:Por qué] lo hará [a:{a}]?',f'¿[p:Qué] hará [a:{a}] y por qué?') if es else
             (f'[p:What] will [a:{a}] do?',f'[p:Why] will [a:{a}] do that?',f'[p:What] will [a:{a}] do and why?'))[i%3]
    elif kind=='context':
        k=(i//4)%2
        q=_event(kind,theme=('Monday','Tuesday')[k])
        ask=('¿[p:Quién] aparece el [t:'+('lunes','martes')[k]+']?' if es else f'[p:Who] is mentioned for [t:{q[2]}]?')
    else:
        q=_event(kind,a)
        ask=f'¿Qué corresponde a la [p:pista] de [a:{a}]?' if es else f'What fits the [p:clue] by [a:{a}]?'
    return facts,(q,ask)


def bind(pattern,event,lang):
    substitutions = {k:(_ES.get(v,v) if lang=='es' else v) for k,v in zip(ROLES,event)}
    return pattern.format(**substitutions)


def realize(world,i,side,lang,frame,*,status=None,other=False):
    task=world[0]
    grid,_=pair(world,i)[side]
    facts=[e for e in grid[:-1] if e[0]]
    q=grid[-1]
    if other:
        if task in WORDS or task in ('study','cook'):
            person=next(e[1] for e in facts if e[1]!=q[1] and (task not in WORDS or
                        e[-1]!=resolve(facts,q)[0]))
            q=_event(q[0],person)
        else:
            item=next(e[2:4] for e in facts if e[2:4]!=q[2:4])
            q=_event(task,theme=item[0],color=item[1])
    if status is not None:
        # Perturb only the queried object. Preserve the other object's assertions.
        loc=resolve(facts,q)[0]
        def edit(e):
            if e[2:4]!=q[2:4]:
                return e
            if status==0:
                return (*e[:6],'-','')
            if status==1:
                return (*e[:5],loc,e[6],'')
            return (*e[:6],'+','')
        facts=list(map(edit,facts))
    def select(e):
        if task in WORDS:
            return int(e[-1]==SENSES['study' if task=='study-noun' else task][1][0])
        return int(e[6]=='-')
    return [(e,bind(frame[select(e)],e,lang)) for e in facts], (q,bind(frame[2],q,lang))


def example(facts,query):
    return dict(p=facts,q=[query],answer=resolve([e for e,_ in facts],query[0]))


def training(pools,lang,frames):
    # Frame choices do not depend on participant IDs or answer; clause order
    # is shared by both diversity conditions.
    for block in range(1000):
        items = [(task,3*block+j) for task in TASKS[lang] for j in range(3)]
        items += [(k,block) for k in AUX]
        Random(f'18x:order:{block}').shuffle(items)
        for task,i in items:
            for side in (0,1):
                for variant in (0,1):
                    out=[]
                    for diverse in (False,True):
                        if task in AUX[:-1]:
                            facts,q = auxiliary(task,i,lang,side)
                        else:
                            status=task=='status'
                            k='at' if status else task
                            world=pools[k][1][i]
                            patterns=frames[k,lang]
                            idx=(i+variant)%6 if diverse else 0
                            fi=idx+1 if idx else variant
                            qi=(5*i+variant)%6 if diverse else 0
                            pattern=(*patterns[fi][:2],patterns[qi+1 if qi else variant][2])
                            facts,q=realize(world,i//6 if task in WORDS else i,side,lang,pattern,status=i%3 if status and side else None)
                        out.append(example(facts[::-1] if variant else facts,q))
                    yield task,i,out


def evaluation(pools,lang,train,held,split):
    if split not in ('dev','test'):
        raise ValueError(split)
    for task in TASKS[lang]:
        for edge in 'SH':
            for i,w in enumerate(pools[task][0][split+'-'+edge]):
                for surface in 'FU':
                    f=train[task,lang] if surface=='F' else held[task,lang]
                    offset=0 if split=='dev' else 4
                    a=(i//2)%2 if surface=='F' else offset+(i//2)%4
                    b=(i//4)%2 if surface=='F' else offset+(i//8)%4
                    frame=(*f[a][:2],f[b][2])
                    base=example(*realize(w,i,0,lang,frame))
                    change=example(*realize(w,i,1,lang,frame))
                    current=realize(w,i,0,lang,frame,status=i%3 if task=='at' else None,other=task!='at')
                    broad=example(*current)
                    stable=example(base['p'][::-1],base['q'][0])
                    if base['answer']==change['answer'] or base['answer']==broad['answer']:
                        raise ValueError('unchanged contrast')
                    for kind,right in [('bag',change),('broad',broad),('stable',stable)]:
                        yield (task,i,surface+edge,kind), (base,right)


@lru_cache(maxsize=50000)
def annotated(text):
    words=[]
    pointers={}
    cursor=0
    for match in re.finditer(r'\[([patcrlnv]+):([^\[\]]+)\]',text):
        words.extend(source(text[cursor:match.start()]).split())
        for role in match[1]:
            if role in pointers:
                raise ValueError(f'duplicate role in {text}')
            pointers[role]=len(words)
        words.extend(source(match[2]).split())
        cursor=match.end()
    words.extend(source(text[cursor:]).split())
    if '[' in words or ']' in words:
        raise ValueError(text)
    return words,pointers
