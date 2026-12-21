"""CPU-only synthetic sensitivity for the 18B2 UH changed-bag contrast."""

import argparse
import json
from statistics import NormalDist

import numpy as np


FAMILIES, WORLDS, LANGS, STARTS, FRAMES = 5, 32, 2, 3, 4
N = FAMILIES * WORLDS * LANGS * STARTS
BOOT_SEED = 18042


def bootstrap_weights(draws):
    """One resampling plan reused across trials; columns are family-major blocks."""
    rng = np.random.default_rng(BOOT_SEED)
    indices = rng.integers(WORLDS, size=(draws, FAMILIES, WORLDS))
    indices += np.arange(draws * FAMILIES).reshape(draws, FAMILIES, 1) * WORLDS
    return np.bincount(indices.ravel(), minlength=indices.size).reshape(draws, -1).astype('f')


def latent(rng, trials, block, frame):
    # Independent standard normals. Half the block variance is language-specific.
    shape = trials, FAMILIES
    shared = rng.standard_normal((*shape, WORLDS, 1, 1))
    local = rng.standard_normal((*shape, WORLDS, LANGS, 1))
    construction = rng.standard_normal((*shape, FRAMES, LANGS, 1))
    noise = rng.standard_normal((*shape, WORLDS, LANGS, STARTS))
    return (np.sqrt(block / 2) * (shared + local)
            + np.sqrt(frame) * construction.repeat(WORLDS // FRAMES, axis=2)
            + np.sqrt(1 - block - frame) * noise)


def differences(z, effect, discordance):
    # Ties need no split into both-correct and both-wrong for a paired contrast.
    quantile = NormalDist().inv_cdf
    loss = quantile((discordance - effect) / 2)
    win = quantile(1 - (discordance + effect) / 2)
    return (z > win).astype(np.int8) - (z < loss).astype(np.int8)


def evaluate(d, weights):
    blocks = d.sum(axis=(3, 4)).reshape(len(d), -1).astype('f')
    total = blocks.sum(axis=1)
    # Integer counts are exact in float32; compare before converting to pp.
    draws = blocks @ weights.T
    low, high = np.percentile(draws, [2.5, 97.5], axis=1)
    size = total >= N // 20
    positive = low > 0
    languages = (d.sum(axis=(1, 2, 4)) > 0).all(axis=1)
    starts = (d.sum(axis=(1, 2, 3)) > 0).sum(axis=1) >= 2
    return {
        'mean_pp': float(total.mean(dtype=float) * 100 / N),
        'across_trial_sd_pp': float(total.std(dtype=float, ddof=1) * 100 / N),
        'mean_interval_width_pp': float((high - low).mean() * 100 / N),
        'p_at_least_5pp': float(size.mean()),
        'p_lower_above_zero': float(positive.mean()),
        'p_both': float((size & positive).mean()),
        'p_both_and_sign_checks': float((size & positive & languages & starts).mean()),
    }


def simulate(trials=1000, seed=18203, draws=2000):
    if trials < 2 or draws < 2 or seed < 0:
        raise ValueError('require trials and draws >= 2, seed >= 0')
    weights = bootstrap_weights(draws)
    rows = []
    for block, frame, discordance in [(0.35, 0.05, 0.25), (0.35, 0.15, 0.25),
                                      (0.60, 0.15, 0.25), (0.35, 0.05, 0.40)]:
        z = latent(np.random.default_rng(seed), trials, block, frame)
        for pp in (0, 3, 5, 8, 10):
            d = differences(z, pp / 100, discordance)
            rows.append(dict(block_variance=block, frame_variance=frame,
                             discordance=discordance, true_pp=pp, **evaluate(d, weights)))
    return {
        'scope': 'Synthetic UH B2 minus A2 paired passage exact; CPU; no observations',
        'trials': trials, 'seed': seed, 'bootstrap_seed': BOOT_SEED, 'draws': draws,
        'protocol_draw_count': draws == 2000,
        'max_probability_mcse': 0.5 / np.sqrt(trials),
        'assumptions': [
            '5 families x 32 paired blocks x 2 input languages x 3 starts; equal weights.',
            'Illustrative, not fitted. Paired differences +1/-1 have probabilities (discordance +/- effect)/2.',
            'Gaussian latent correlations (not binary): block/2 across languages, block + frame across starts within language, frame across distinct blocks sharing a language-specific construction.',
            'Four balanced passage frames per family and language, eight blocks each. All random effects redrawn each trial. Common random numbers across scenarios.',
            'Paired percentile 95% intervals resample blocks within family, retaining all six outcomes. Same bootstrap plan each trial; MCSE bound conditional on plan.',
        ],
        'limitations': [
            'Intervals condition on frames and starts; across-trial SD includes new frames. Null positive rates are not calibrated tests for new frames.',
            'Homogeneous marginal effects; no global fit, writer or start shocks, frame deletion analysis or distinct lexical difficulty model.',
            'Sign checks require both languages and >=2 starts positive. FS regression not simulated: UH pass probability is an upper bound, not full decision power or qualification.',
        ],
        'scenarios': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=18203)
    parser.add_argument('--draws', type=int, default=2000, help='Use 2000 for protocol intervals')
    args = parser.parse_args()
    try:
        print(json.dumps(simulate(**vars(args)), allow_nan=False))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
