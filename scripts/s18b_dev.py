"""18B CPU dev-only exact diagnostic. Does not open confirmation or grade meaning."""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence

from .s18b_data import resolve
from .s18b_prepare import BANK_PIN, LANGS, BOS, EOS, decode_text, digest, encode_text
from .s18b_system import MODULAR, System, argmax
from .train_s18b import ARMS, MATCHES, PRIMARY, SEEDS


def panel(folder, tokenizer, lang):
    if lang not in LANGS:
        raise ValueError('unknown language')
    raw = (folder/'manifest.json').read_bytes()
    if digest(raw) != BANK_PIN:
        raise ValueError('unexpected bank')
    name = f'{lang}-dev.jsonl'
    data = (folder/name).read_bytes()
    if digest(data) != json.loads(raw)['files'][name]['sha256']:
        raise ValueError('corrupt dev panel')
    pairs = [json.loads(line) for line in data.splitlines()]
    if len(pairs) != 640 or any(p['split'] != 'dev' or p['lang'] != lang for p in pairs):
        raise ValueError('wrong dev panel')
    def encode(key):
        return pad_sequence([torch.tensor(encode_text(tokenizer, item[key]))
                             for p in pairs for item in p['items']], batch_first=True)
    return pairs, encode('passage'), encode('question')


def canonical(pack, tok):
    # Code baselines are scored by actual single-unit identities, not a text decoder.
    codes = pack['train']['codes'].flatten(0,1)
    mapping = {}
    for i, code in enumerate(codes.tolist()):
        if code[1] == 1 and code[0] not in mapping:
            mapping[code[0]] = {l:decode_text(tok, pack['train']['text_'+l].flatten(0,1)[i,1:].tolist())
                                for l in LANGS}
    return mapping


@torch.inference_mode()
def predict(model, p, q, src, tok, mapping):
    def render(seq):
        return [decode_text(tok, row) for row in seq.tolist()]
    def concepts(ids):
        clean = model.codec.unpack_answers(model.codec.answers(ids))
        return [row[0] if row[1] == 1 else 0 for row in clean.tolist()]
    extra = {}
    if model.arm in MODULAR:
        calls = []
        hook = model.parts['core'].register_forward_hook(lambda _, args, logits: calls.append((args[0], logits)))
        try:
            out = model.read(p, q, src)
        finally:
            hook.remove()
        (wire, logits), = calls
        extra['core'] = [model.labels[i] for i in concepts(argmax(logits))]
        extra['rule'] = []
        for row in model.codec.unpack_events(wire).tolist():
            events = [tuple(model.labels[i] for i in record) for record in row]
            extra['rule'].append(' '.join(resolve(events[:-1], events[-1])))
    elif model.arm == 'text':
        out = {l:model.parts['control'].decode(p, q, p.new_full((len(p),), j), BOS, EOS)
               for j,l in enumerate(LANGS)}
    else:
        ids = concepts(argmax(model.parts['restricted'](p,q)))
        return {l:[mapping.get(i, {}).get(l) for i in ids] for l in LANGS}, extra
    return {l:render(out[l]) for l in LANGS}, extra


def measure(model, name, seed, panels, tok, mapping):
    for src, (pairs, passages, questions) in panels.items():
        for start in range(0,len(pairs),16):
            sl = slice(2*start,2*(start+16))
            out, extra = predict(model, passages[sl], questions[sl], src, tok, mapping)
            for j,pair in enumerate(pairs[start:start+16]):
                members = slice(2*j,2*j+2)
                for dst in LANGS:
                    gold = [t[dst] for t in pair['targets']]
                    pred = out[dst][members]
                    if model.arm in ('question','bag') and pair['kind']=='bag' and pred[0]!=pred[1]:
                        raise ValueError('restricted predictor changed on identical input')
                    yield dict(arm=name, seed=seed, src=src, dst=dst, id=pair['id'],
                               family=pair['family'], world=pair['world'], kind=pair['kind'],
                               gold=gold, pred=pred, correct=[a==b for a,b in zip(gold,pred,strict=True)],
                               **{k:v[members] for k,v in extra.items()})


def evaluate(pack, bank: Path, fetch, dest: Path):
    tok = Tokenizer.from_str(pack['tokenizer'])
    panels = {l:panel(bank,tok,l) for l in LANGS}
    mapping = canonical(pack,tok)
    if any(t not in mapping.values() for pairs,_,_ in panels.values() for p in pairs for t in p['targets']):
        raise ValueError('uncovered dev answer')
    dest.mkdir(exist_ok=False)
    for seed in SEEDS:
        for arm in ARMS:
            state = fetch(f'{seed}-{arm}')
            model = System(arm,seed,pack['manifest'],pack['vectors']).eval()
            model.load_state_dict(state['model'])
            def record(name):
                with (dest/f'{seed}-{name}.jsonl').open('x') as f:
                    for row in measure(model,name,seed,panels,tok,mapping):
                        print(json.dumps(row,ensure_ascii=False),file=f)
                print('Measured',seed,name,flush=True)
            record(arm)
            if arm in PRIMARY:
                model.parts['core'].load_state_dict(state['clean'])
                record(arm+'_clean')
            if arm=='text':
                for step in MATCHES:
                    model.load_state_dict(state['matched'][str(step)])
                    record(f'text_{step}')


def report(dest, bank):
    """Verify a full development matrix before aggregating or comparing arms."""
    from collections import defaultdict
    from .s18b_stats import summarize
    from .s18_frames import STATUS, ROOMS
    from .s18_synthesis import tokens
    from .s18_bank import CUES

    manifest = (bank/'manifest.json').read_bytes()
    if digest(manifest) != BANK_PIN:
        raise ValueError('unknown bank')
    pairs = {}
    for l in LANGS:
        name = f'{l}-dev.jsonl'
        buf = (bank/name).read_bytes()
        if digest(buf) != json.loads(manifest)['files'][name]['sha256']:
            raise ValueError('panel changed')
        for line in buf.splitlines():
            p = json.loads(line)
            pairs[p['id']] = p
    expected = {(k,l) for k in pairs for l in LANGS}
    arms = [*ARMS, *(a+'_clean' for a in PRIMARY), *(f'text_{s}' for s in MATCHES)]
    rows, hashes = [], {}
    metrics = defaultdict(lambda:defaultdict(list))
    for seed in SEEDS:
        for arm in arms:
            path = dest/f'{seed}-{arm}.jsonl'
            raw = path.read_bytes()
            hashes[path.name] = digest(raw)
            pending = expected.copy()
            en = {}
            for line in raw.splitlines():
                r = json.loads(line)
                p = pairs[r['id']]
                dst = r['dst']
                pending.remove((p['id'],dst))
                gold = [t[dst] for t in p['targets']]
                if (r['arm'] != arm or r['seed'] != seed or r['src'] != p['lang'] or
                        r['kind'] != p['kind'] or r['family'] != p['family'] or r['world'] != p['world'] or
                        r['gold'] != gold or r['correct'] != [a==b for a,b in zip(gold,r['pred'],strict=True)]):
                    raise ValueError('prediction alignment')
                rows.append(r)
                m = metrics[arm+'/'+r['src']+'-'+dst]
                if dst == 'en':
                    en[p['id']] = r['correct']
                elif p['kind'] == 'bag':
                    m['both_outputs_pair'].append(all(en[p['id']]) and all(r['correct']))
                if p['kind'] == 'bag':
                    # Different targets: identical output strings cannot both be
                    # correct under any fixed whole-answer meaning map.
                    m['distinct_valid'].append(None not in r['pred'] and r['pred'][0] != r['pred'][1])
                    for channel in ('core','rule'):
                        if channel in r:
                            m[channel+'_pair'].append(r[channel]==[t['en'] for t in p['targets']])
                    if p['family'] in CUES:
                        word, = [w for w in CUES[p['family']][LANGS.index(r['src'])]
                                 if w in tokens(p['items'][0]['question'])]
                        m['word_'+word].append(all(r['correct']))
                col = LANGS.index(dst)
                statuses = {v[col] for v in STATUS.values()}
                for pred, target, hit in zip(r['pred'],gold,r['correct'],strict=True):
                    m['invalid'].append(pred is None)
                    if p['kind']=='broad' and p['family']=='polarity':
                        if target in statuses:
                            key = 'missing' if target==STATUS['missing'][col] else 'conflict'
                            m[key].append(hit)
                            m['unsupported_room'].append(pred in {v[col] for v in ROOMS})
                        else:
                            m['false_refusal'].append(pred in statuses)
            if pending:
                raise ValueError('incomplete development bank')
    rates = {k:{key:sum(v)/len(v) for key,v in cell.items()} for k,cell in metrics.items()}
    return dict(scope='development exact only', hashes=hashes, rows=len(rows),
                scores=summarize(rows), diagnostics=rates)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--bank',type=Path,default=Path('prepared/s18-bank'))
    args = parser.parse_args()
    summary = report(args.dest,args.bank)
    with (args.dest/'summary.json').open('x') as file:
        json.dump(summary,file,indent=2,allow_nan=False)
