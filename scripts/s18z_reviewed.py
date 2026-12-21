"""18Z independent AI review revisions; build fresh banks, never mutate sources."""
from .s18x_data import annotated
from .s18y_prepare import banks as prior
from .s18z_rate import FRAMES as RATE
from .s18z_monitor import FRAMES as MONITOR
from .s18z_locked_en import FRAMES as EN
from .s18z_locked_es import FRAMES as ES


def signature(triple):
    return tuple(tuple(annotated(s)[0]) for s in triple[:2])


def banks():
    from .s18z_fix_en import correct as english
    from .s18z_fix_es import correct as spanish
    result = {name:{k:list(v) for k,v in group.items()} for name,group in
              [('rate',RATE),('monitor',MONITOR),('locked',EN|ES)]}
    english(result)
    spanish(result)
    # A bank in a plaza can also be a branch office. Make the bench explicit.
    bank = result['monitor']['banco','es']
    bank[7] = ('[a:{a}] se sentó en un [pv:banco] de madera para leer el diario.', *bank[7][1:])
    train,old,_,_ = prior()
    for key in train:
        seen = {signature(f) for f in train[key]+old[key]}
        # Remove identical assertion-pair renderers. A different preamble is
        # not evidence of a genuinely new syntactic construction.
        for name,group in result.items():
            for i,f in enumerate(group[key]):
                if signature(f) in seen:
                    choices = ('in fact, ', 'to be precise, ', 'actually, ', 'specifically, ') if key[1]=='en' else (
                        'de hecho, ', 'en concreto, ', 'en realidad, ', 'para ser exactos, ')
                    for prefix in choices:
                        variant = tuple(prefix+s if s else '' for s in f[:2])+(f[2],)
                        if signature(variant) not in seen:
                            group[key][i] = f = variant
                            break
                    else:
                        raise ValueError(('duplicate wording',name,key,i))
                seen.add(signature(f))
    return result
