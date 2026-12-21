"""CPU preflight only. No held-out inference, persisted fits or GPU allocation."""
import argparse
import io
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from .s18b_prepare import BANK_PIN, BOS, EOS, check_independence, digest, prepare
from .s18b_schema import VERSION
from .s18b_system import ARMS, SEEDS, System, count


def load(folder):
    manifest = json.loads((folder/'manifest.json').read_bytes())
    pack = torch.load(folder/'stream.pt', map_location='cpu', weights_only=True)
    if (manifest != pack['manifest'] or manifest['schema'] != VERSION
            or manifest['bank_pin'] != BANK_PIN or manifest['seeds'] != list(SEEDS)
            or manifest['bank'] != {'inputs':7840, 'bag_pairs':1000}
            or manifest['labels'] != pack['labels'] or len(pack['labels']) != manifest['concepts']
            or manifest['codebook'] != digest(pack['vectors'].numpy().tobytes())
            or manifest['groups_digest'] != digest(json.dumps(pack['groups']).encode())
            or manifest['tokenizer'] != digest(pack['tokenizer'].encode())):
        raise ValueError('stream metadata mismatch')
    if set(pack['train']) != set(manifest['tensors']):
        raise ValueError('missing tensors')
    for name, t in pack['train'].items():
        if (t.dtype != torch.int16 or list(t.shape) != manifest['shapes'][name]
                or digest(t.numpy().tobytes()) != manifest['tensors'][name]):
            raise ValueError(f'stream mismatch: {name}')
    return pack


def dummy(manifest):
    """Keep shapes, replace every training value for the disposable optimizer check."""
    gen = torch.Generator().manual_seed(18042)
    result = {}
    for key, shape in manifest['shapes'].items():
        if key == 'fields':
            value = torch.randint(2, manifest['concepts'], shape[1:], generator=gen)
            value[:, 4:7] = 0
        elif key == 'codes':
            value = torch.randint(2, manifest['concepts'], shape[1:], generator=gen)
            value[:, 2:] = torch.tensor([1, 0, 0])
        else:
            value = torch.randint(3, manifest['vocab'], shape[1:], generator=gen)
            value[:, 0] = BOS
            value[:, -1] = EOS
        result[key] = value
    return result


def exercise(arm, seed, manifest, vectors, batch):
    model = System(arm, seed, manifest, vectors)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)

    def step(i):
        optimizer.zero_grad(set_to_none=True)
        losses = model.losses(batch, i)
        if set(losses) != set(model.parts):
            raise ValueError('unexercised component')
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite loss')
        loss.backward()
        for module in model.parts.values():
            if any(p.grad is None for p in module.parameters()):
                raise ValueError('disconnected parameter')
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)

    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as counter:
            step(0)
        optimizer.step()
        buffer = io.BytesIO()
        torch.save((model.state_dict(), optimizer.state_dict()), buffer)
        step(1)
        optimizer.step()
        expected = {k:v.clone() for k,v in model.state_dict().items()}
        buffer.seek(0)
        state, optim = torch.load(buffer, weights_only=True)
        model.load_state_dict(state)
        optimizer.load_state_dict(optim)
        step(1)
        optimizer.step()
    if not all(torch.equal(expected[k], v) and torch.isfinite(v).all()
               for k,v in model.state_dict().items()):
        raise ValueError('non-reproducible optimizer replay')
    return dict(parameters=count(model), components={k:count(v) for k,v in model.parts.items()},
                counted_flops=counter.get_total_flops())


def preflight(folder, bank=None):
    pack = load(folder)
    m = pack['manifest']
    if bank is not None:
        other = prepare(m['steps'], bank)
        if other['manifest'] != m:
            raise ValueError('training stream rebuild differed')
    batch = dummy(m)
    checks = {}
    for arm in ARMS:
        for seed in SEEDS:
            info = exercise(arm, seed, m, pack['vectors'], batch)
            if info != checks.setdefault(arm, info):
                raise ValueError('work or size varies by initialization')
        print('Checked', arm, info['parameters'], 'parameters', flush=True)
    return dict(scope='CPU dummy replay only', torch=str(torch.__version__), seeds=SEEDS,
                manifest_sha256=digest((folder/'manifest.json').read_bytes()),
                independent_inputs=check_independence(pack['train']), rebuilt=bank is not None, arms=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stream', type=Path)
    parser.add_argument('--rebuild-with-bank', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a fresh output file')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = preflight(args.stream, args.rebuild_with_bank)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        json.dump(report, out, indent=2, sort_keys=True, allow_nan=False)


if __name__ == '__main__':
    main()
