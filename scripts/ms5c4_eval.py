"""One locked CPU-only readout of the previously selected MS5C.3 equality cores."""
import json
from pathlib import Path
import platform
import sys
import time

import tokenizers
import torch

from . import ms5c1_eval as ev
from .ms5c1_plan import pin
from .ms5c1_reduce import FAMILIES, keys, require
from .ms5c2_report import load, write
from .ms5c3_report import model
from .ms5c4_inventory import report
from .run_ms5a import MANIFEST, checked, fingerprint
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_rows
from .s18b_schema import SEEDS

PANEL = '879895b960656469a84c3cfa28265122861719da7791291a60f2285e7fca488b'
STEPS = dict(zip(SEEDS, (125000,175000,115000), strict=True))
ROUTES = ('original','selected','query_only','blank')
BLOCKS = (*FAMILIES,'singles')


def selected():
    prior = report('ms5c3')
    result = {}
    for seed, step in STEPS.items():
        k = f'equality-{seed}'
        require(prior['locked'][k]['selected']==step, 'wrong selection')
        row, = (r for r in prior['fit']['traces'][k] if r['step']==step)
        result[k] = dict(step=step, sha256=row['sha256'])
    return result


def restore_panel(data):
    keys(data,BLOCKS)
    require(pin(data)==PANEL, 'wrong panel')
    result = {}
    for f,rows in data.items():
        require(len(rows)==(44 if f=='singles' else 128), 'incomplete panel')
        result[f] = [dict(r, facts=tuple(map(tuple,r['facts'])), query=tuple(r['query']),
                          answer=tuple(r['answer'])) for r in rows]
    return result


def prepare(folder, encoders, study, panel_path):
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json',manifest['tokenizer']).decode())
    panel = restore_panel(json.loads(panel_path.read_bytes()))
    batches = {k:encode_rows(rows,manifest['labels'],tok) for k,rows in panel.items()}
    systems = {}
    pins = selected()
    for s in SEEDS:
        name = f'equality-{s}'
        partner = ev.language_system(folder,encoders,s,manifest)
        core = model(study,name).parts['core'].eval().requires_grad_(False)
        load(study,core,name,pins[name])
        systems[s] = partner,core
    return panel,batches,tok,systems


def collect(system, core, tok, panel, batches):
    original = system.parts['core']
    before = fingerprint(system),fingerprint(core)
    details, replay, errors = {},{},{}
    for key,rows in panel.items():
        batch = batches[key]
        errors[key] = {}
        wire = system.codec.answers(batch['codes'])
        for lang in LANGS:
            generated = system.parts['dec_'+lang].decode(wire,BOS,EOS).tolist()
            errors[key][lang] = sum(decode_text(tok,ids)!=r['text'][lang]
                                     for ids,r in zip(generated,rows,strict=True))
        details[key] = {}
        details[key]['original'], replay[key] = ev._family(system,tok,batch,'original')
    try:
        for route in ROUTES[1:]:
            system.parts['core'] = ev.Blank(len(system.labels)).eval() if route=='blank' else core
            for key,batch in batches.items():
                details[key][route],_ = ev._family(system,tok,batch,route)
    finally:
        system.parts['core'] = original
    for key,batch in batches.items():
        require(ev._family(system,tok,batch,'original')==(details[key]['original'],replay[key]),
                'reinstalled original differs')
    require(before==(fingerprint(system),fingerprint(core)), 'weight drift')
    return details, errors, pin(before)


@torch.inference_mode()
def run(action, folder, encoders, study, panel_path, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    panel,batches,tok,systems = prepare(folder,encoders,study,panel_path)
    if action=='preflight':
        print('Validated inputs without inference:', PANEL, selected())
        return
    require(action=='score', 'unknown mode')
    out.mkdir(exist_ok=False)
    write(out/'started.json',dict(panel=PANEL, weights=selected(), start=time.time()))
    start = time.monotonic()
    hashes,errors,states = {},{},{}
    for seed,(system,core) in systems.items():
        details,errors[str(seed)],states[str(seed)] = collect(system,core,tok,panel,batches)
        path = out/f'{seed}.json'
        write(path,details)
        hashes[path.name] = digest(path.read_bytes())
        print('Completed and restored',seed,flush=True)
    write(out/'receipt.json',dict(panel=PANEL,weights=selected(),returns=hashes,decoder_errors=errors,
          restored=True,states=states,threads=torch.get_num_threads(),seconds=time.monotonic()-start,
          torch=str(torch.__version__),python=platform.python_version(),tokenizers=tokenizers.__version__))


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
