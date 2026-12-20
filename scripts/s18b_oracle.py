"""Post-hoc boundary isolation on dev bag worlds only. Not reader inference."""
import torch
from tokenizers import Tokenizer

from . import s18_bank as bank, s18_frames as f
from .s18b_data import _event, resolve
from .s18b_dev import panel
from .s18b_prepare import LANGS
from .s18b_schema import records
from .s18b_system import predict_fields, argmax


def graph(family, lang, args, i, side):
    """Independent semantic projection of the two changed bag realizations."""
    if family in ('polarity', 'roles'):
        item = args[0] if family=='polarity' else args[2]
        _, color, noun = item[0].split(' ', 2)
        if family=='polarity':
            rooms = [x[0] for x in args[1:]]
            facts = [_event('at',theme=noun,color=color,place=rooms[j^side],polarity=sign)
                     for j,sign in enumerate(('+','-'))]
            return facts, _event('at',theme=noun,color=color)
        return [_event('give',args[side],noun,color,args[1-side],polarity='+')], _event('give',theme=noun,color=color)
    who = args[(i//2)%2]
    names = args[::-1] if side else args
    col = LANGS.index(lang)
    if family=='combined':
        pred = ('study','cook')[col]
        rooms = [f.ROOMS[(3,4,7)[i%3]][0], f.ROOMS[(0,2)[col]][0]]
        return [_event(pred,person,place=rooms[k^j],polarity=sign)
                for k,person in enumerate(names) for j,sign in enumerate(('+','-'))], _event(pred,who)
    word = bank.CUES[family][col][i%2]
    return [_event('sense',person,polarity='+',value=f.SENSES[word][j][0])
            for j,person in enumerate(names)], _event('sense',who)


def oracle_inputs(folder, pack):
    index = {v:i for i,v in enumerate(pack['labels'])}
    worlds = {w:(i,args) for split,fam,kind,i,w,args in bank.worlds() if split=='dev' and kind=='bag'}
    result = {}
    for lang in LANGS:
        pairs,p,q = panel(folder, Tokenizer.from_str(pack['tokenizer']), lang)
        for fam in bank.FAMILIES:
            rows, fields, gold = [], [], []
            for j,pair in enumerate(pairs):
                if pair['kind']!='bag' or pair['family']!=fam:
                    continue
                i,args = worlds[pair['world']]
                sides = [bank.render(lang,'dev',fam,'bag',args,i,pair['order'],side)[0] for side in (0,1)]
                for k,item in enumerate(pair['items']):
                    facts,query = graph(fam,lang,args,i,sides.index(item))
                    target = pair['targets'][k]['en']
                    if resolve(facts,query)!=(target,):
                        raise ValueError('incorrect oracle projection')
                    rows.append(2*j+k)
                    fields.append([[index[v] for v in row] for row in records(facts,query)])
                    gold.append([index[target],1,0,0,0])
            if len(rows)!=64:
                raise ValueError('incorrect family coverage')
            result[lang+'/'+fam] = p[rows],q[rows],torch.tensor(fields),torch.tensor(gold)
    return result


@torch.inference_mode()
def isolate(model, inputs):
    result = {}
    for key,(p,q,fields,gold) in inputs.items():
        lang = key.split('/')[0]
        enc = model.parts['enc_'+lang]
        codec = model.codec
        pred = codec.unpack_events(codec.events(argmax(predict_fields(enc,p,q))))
        def rate(x):
            return x.view(-1,2).all(1).float().mean().item()
        def core(x):
            generated = codec.unpack_answers(codec.answers(argmax(model.parts['core'](codec.events(x)))))
            return rate(generated.eq(gold).all(1))
        def bag(rows):
            return sorted(tuple(r) for r in rows[:-1])
        same = [bag(a)==bag(b) for a,b in zip(fields.tolist(),pred.tolist(),strict=True)]
        result[key] = dict(fact_set=rate(torch.tensor(same)), query=rate(pred[:,7].eq(fields[:,7]).all(1)),
                           predicted=core(pred), gold=core(fields),
                           gold_query=core(torch.cat((pred[:,:7],fields[:,7:]),1)),
                           gold_facts=core(torch.cat((fields[:,:7],pred[:,7:]),1)))
    return result
