"""18Z locked paired analysis (rates, not percentage points).

CPU simulation: python -m scripts.s18z_stats --sensitivity runs/s18z-audit/sensitivity.json
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np


ARMS = ('S', 'W', 'D')
STARTS = ('18001', '18002', '18003')  # paired indices; ES uses +100
LANGUAGES = ('en', 'es')
FAMILIES = ('location', 'transfer', 'pos', 'sense', 'activity')
SHAPE = (3, 3, 2, 5, 64)
SEED = 18042
DRAWS = 10_000
TAIL = .05 / (2 * 3)


def _weights():
    # A row contains five independently resampled families. Reuse that row
    # across all contrasts; only the matched frame index is exchangeable.
    rng = np.random.default_rng(SEED)
    return rng.multinomial(16, np.full(16, 1 / 16), (DRAWS, 5)).reshape(DRAWS, 80)


def _intervals(weights, totals):
    # Each column is one contrast, with 24 paired observations per frame.
    samples = weights @ totals
    return np.quantile(samples, [TAIL, 1 - TAIL], axis=0) / (80 * 24)


def _summary(values):
    return {
        'mean': float(values.mean()),
        'starts': dict(zip(STARTS, values.mean(axis=(1, 2, 3)).tolist())),
        'languages': dict(zip(LANGUAGES, values.mean(axis=(0, 2, 3)).tolist())),
        'families': dict(zip(FAMILIES, values.mean(axis=(0, 1, 3)).tolist())),
        'start_by_language': values.mean(axis=(2, 3)).tolist(),
    }


def describe(scores):
    """Descriptive macro rates for any balanced snapshot or diagnostic panel."""
    values = np.asarray(scores, dtype=float)
    if values.shape != SHAPE or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f'expected finite rates in [0, 1] with shape {SHAPE}')
    return {name: _summary(arm) for name, arm in zip(ARMS, values)}


def _omissions(frames):
    family = frames.sum(axis=1)
    others = family.sum() - family
    # Drop one frame, not its family weight. Keeping integer totals until
    # the final division also avoids cancellation on binary outcomes.
    without = (15 * others[:, None] + 16 * (family[:, None] - frames)) / (5 * 15 * 16 * 24)
    return {
        'leave_one_family_out': dict(zip(FAMILIES, (others / (4 * 16 * 24)).tolist())),
        'leave_one_triple_out': dict(zip(FAMILIES, without.tolist())),
    }


def _decision(name, uh, fs, interval):
    low, high = interval
    gain = uh['mean']
    # Allow only float64 reduction noise on inclusive rate thresholds.
    eps = 8 * np.finfo(float).eps
    if name == 'D-W':
        if low > 0 and gain >= .03 - eps:
            return 'D'
        if high < 0 and gain <= -.03 + eps:
            return 'W'
        return 'unresolved'
    useful = (gain >= .05 - eps and low > 0 and min(uh['languages'].values()) > 0
              and sum(x > 0 for x in uh['starts'].values()) >= 2 and fs['mean'] >= -.03 - eps)
    return 'useful' if useful else 'not established'


def analyze(passage, familiar):
    """Selected UH and FS both-member scores, in SHAPE order; no fit selection.

    Last axis: frame 0 worlds 0..3, frame 1 worlds 4..7, etc. Starts and
    languages are fixed, paired across arms, never bootstrap replicates.
    """
    passage, familiar = (np.asarray(x, dtype=float) for x in (passage, familiar))
    summaries = {'UH': describe(passage), 'FS': describe(familiar)}
    pairs = [(1, 0), (2, 0), (2, 1)]
    differences = np.stack([passage[i] - passage[j] for i, j in pairs])
    frames = differences.reshape(3, 3, 2, 5, 16, 4).sum(axis=(1, 2, 5))
    intervals = _intervals(_weights(), frames.reshape(3, 80).T).T.tolist()
    contrasts = {}
    for k, (i, j) in enumerate(pairs):
        name = f'{ARMS[i]}-{ARMS[j]}'
        uh = _summary(differences[k])
        fs = _summary(familiar[i] - familiar[j])
        contrasts[name] = {
            'UH': uh, 'FS': fs, 'interval': intervals[k], **_omissions(frames[k]),
            'decision': _decision(name, uh, fs, intervals[k]),
        }
    return {'scores': summaries, 'contrasts': contrasts, 'bootstrap': {
        'seed': SEED, 'draws': DRAWS, 'confidence': 1 - 2 * TAIL,
        'unit': 'matched triple within family', 'conditional_on': 'authors and starts',
    }}


def sensitivity():
    """Illustrative paired D-W sensitivity, not estimates from reader data.

    A pair shares a uniform half the time and otherwise uses independent
    uniforms. Each observation independently copies the frame's entire pair
    with probability sqrt(ICC); two differences then correlate by ICC.
    """
    seed, trials = 18043, 1000
    rng = np.random.default_rng(seed)
    weights = _weights().astype(float)
    rows = []

    def paired(n, gain):
        a, b, share = rng.random((3, 100, 80, n))
        return (np.where(share < .5, a, b) < .5 + gain).astype(float) - (a < .5)

    for icc in (.05, .20):
        for gain in (0., .03, .05):
            results = []
            for _ in range(trials // 100):
                copied = rng.random((100, 80, 24)) < np.sqrt(icc)
                delta = np.where(copied, paired(1, gain), paired(24, gain))
                totals = delta.sum(axis=2).T
                low, high = _intervals(weights, totals)
                results.append((totals.mean(axis=0) / 24, low, high))
            estimate, low, high = np.concatenate(results, axis=1)
            rows.append({
                'difference_icc': icc, 'true_gain': gain,
                'mean_estimate': float(estimate.mean()),
                'mean_interval_width': float((high - low).mean()),
                'coverage': float(((low <= gain) & (gain <= high)).mean()),
                'excludes_zero': float(((low > 0) | (high < 0)).mean()),
                'D': float(((low > 0) & (estimate >= .03)).mean()),
                'W': float(((high < 0) & (estimate <= -.03)).mean()),
            })
    cpu = platform.processor() or platform.machine()
    if Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    return {
        'cpu': cpu, 'numpy': np.__version__, 'python': platform.python_version(),
        'simulation_seed': seed, 'trials_per_cell': trials, 'bootstrap_seed': SEED,
        'draws': DRAWS, 'confidence': 1 - 2 * TAIL,
        'design': 'D-W; 5 families x 16 frames x 24 paired outcomes; fixed starts and languages',
        'model': 'W=.50, D=.50+gain; uniforms shared with probability .5; copy frame pair with probability sqrt(ICC)',
        'interpretation': 'Synthetic scenarios only. D and W are shape decision frequencies, not usefulness vs S.',
        'scenarios': rows,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensitivity', type=Path, required=True, metavar='JSON')
    output = parser.parse_args().sensitivity
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sensitivity(), indent=2, allow_nan=False) + '\n')
