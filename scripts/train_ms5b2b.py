"""Ten passes over MS5B.2 C, with independent, non-adaptive validation traces."""
import argparse
import json
import os
from pathlib import Path
import time

import tokenizers
import torch

from .run_ms5a import MANIFEST, checked, fingerprint
from .run_ms5b1 import PRIMARY, REGRESSION
from .s18b_noise import canonical_ids
from .s18b_prepare import LANGS, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import argmax, field_loss, predict_fields
from .train_ms5b2 import Fit, STEPS, initial, inputs

FAMILIES = (*PRIMARY, *REGRESSION, 'wording')
NAMES = tuple(f'{s}-{l}' for s in SEEDS for l in LANGS)
CHECKS = range(1000, 50001, 1000)
PARENT = Path('reports/cognition/ms5b2.json')
PARENT_SHA = '7624ad85933653b96251b9a87db813c89242cadf03aaebda222dacd364d34942'


def pin(obj):
    return digest(json.dumps(obj, sort_keys=True).encode())


def prepare(folder, dest):
    from .ms5b2b_data import panels
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    validation, confirmation = panels()
    batches = {}
    for i, panel in enumerate((validation, confirmation)):
        if set(panel) != set(FAMILIES) or any(len(rows) != 128 for rows in panel.values()):
            raise ValueError('incomplete panels')
        for family in FAMILIES:
            data = encode_rows(panel[family], manifest['labels'], tok)
            if not i:
                batches[family] = {k: v for k, v in data.items() if k.startswith(('passage_', 'question_')) or k == 'fields'}
    dest.mkdir(exist_ok=False)
    torch.save(batches, dest/'monitor.pt')
    pins = dict(validation=pin(validation), confirmation=pin(confirmation),
                monitor=digest((dest/'monitor.pt').read_bytes()))
    (dest/'panels.json').write_text(json.dumps(pins)+'\n')
    print(pins)


def joint(pred, gold):
    # Each 8-field tuple fits in 56 bits; sort complete facts, never columns.
    def sorted_facts(x):
        values = x[:, :-1, 0].long()
        for field in x[:, :-1, 1:].unbind(-1):
            values = values * 128 + field
        return values.sort(dim=1).values
    return (sorted_facts(pred) == sorted_facts(gold)).all(1) & (pred[:, -1] == gold[:, -1]).all(1)


@torch.inference_mode()
def validate(net, batches, lang):
    net.eval()
    scores, losses = {}, []
    for family in FAMILIES:
        data = batches[family]
        gold = data['fields']
        logits = predict_fields(net, data['passage_'+lang], data['question_'+lang])
        losses.append(field_loss(logits, gold))
        pred = canonical_ids(argmax(logits), logits.size(-1))
        exact = joint(pred, gold)
        if family in PRIMARY or family == 'wording':
            if family == 'wording':
                over = pred[:, :-1, 0].ne(0).sum(1).gt(3)
                wording = torch.stack((exact, over)).reshape(2, 64, 2).sum(1).tolist()
            exact = exact.view(-1, 2).all(1)
        scores[family] = exact.sum()
    net.train()
    counts = dict(zip(scores, torch.stack(list(scores.values())).tolist(), strict=True))
    return dict(counts=counts, nll=torch.stack(losses).double().mean().item(), wording=wording)


def run(folder, dest, seconds):
    start = time.monotonic()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8' or torch.cuda.get_device_name() != 'Tesla T4':
        raise ValueError('requires deterministic T4 configuration')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    parent = json.loads(checked(PARENT, PARENT_SHA))['fit']
    pack = torch.load(folder/'train.pt', map_location='cpu', weights_only=True)
    if json.loads(json.dumps(pack['info'])) != parent['info']:
        raise ValueError('not the original MS5B.2 stream')
    data = inputs(pack, manifest, 'cuda')['C']
    panels = json.loads((folder/'panels.json').read_bytes())
    checked(folder/'monitor.pt', panels['monitor'])
    batches = torch.load(folder/'monitor.pt', weights_only=True, map_location='cuda')
    fits = {}
    dest.mkdir(exist_ok=False)
    for seed in SEEDS:
        for lang in LANGS:
            name = f'{seed}-{lang}'
            net = initial(seed, lang, manifest)
            if pin(fingerprint(net)) != parent['initial'][name]:
                raise ValueError('different initialization')
            fits[name] = Fit(net.cuda(), data, lang)
    report = dict(hardware=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda, panels=panels,
                  parent=PARENT_SHA, traces={k: [] for k in fits})
    for step in range(1, CHECKS.stop):
        for fit in fits.values():
            fit.tick((step-1) % STEPS)
        if step % 250:
            continue
        metrics = {k: f.check(step) for k, f in fits.items()}
        if time.monotonic()-start > seconds:
            raise TimeoutError('study cap')
        if step not in CHECKS:
            continue
        for name, fit in fits.items():
            record = validate(fit.net, batches, name[-2:])
            state = {k: v.cpu() for k, v in fit.net.state_dict().items()}
            file = dest/f'{name}-{step}.pt'
            torch.save(state, file)
            reread = torch.load(file, weights_only=True, map_location='cpu')
            if any(not torch.equal(reread[k], v) for k, v in state.items()):
                raise ValueError('corrupt checkpoint')
            record.update(step=step, sha256=digest(file.read_bytes()), cumulative=metrics[name])
            report['traces'][name].append(record)
        torch.cuda.synchronize()
        report.update(seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
        (dest/'fit.json').write_text(json.dumps(report, allow_nan=False)+'\n')
        print(step, round(report['seconds'], 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'run'))
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    args = p.parse_args()
    if args.action == 'prepare':
        prepare(args.folder, args.dest)
    else:
        run(args.folder, args.dest, 2400)
