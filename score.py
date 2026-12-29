"""Score hit times against the frozen video ground truth. Do not edit (see RECORD.md).

usage: python score.py [hits.json] [truth.json]     hits.json = a JSON list of hit times in seconds
One-to-one matching within 80 ms. Floor = the same hits shifted to 500 random places.
"""
import json
import sys

import numpy as np

TOL = 0.08


def f1(hits, truth):
    """Greedy in-order one-to-one matching; optimal for sorted points and a fixed tolerance."""
    i = j = n = 0
    while i < len(hits) and j < len(truth):
        d = hits[i] - truth[j]
        if abs(d) <= TOL:
            n, i, j = n + 1, i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return 2 * n / (len(hits) + len(truth)), n


def score(hits, spec):
    lo, hi = spec['span']
    truth = np.array(spec['times'])
    hits = np.sort(np.asarray(hits, float))
    hits = hits[(hits >= lo) & (hits <= hi)]
    value, n = f1(hits, truth)
    shifts = np.random.default_rng(0).uniform(2, hi - lo - 2, 500)
    floor = [f1(np.sort(lo + (hits - lo + s) % (hi - lo)), truth)[0] for s in shifts]
    return value, n, len(hits), len(truth), float(np.mean(floor)), float(np.percentile(floor, 95))


def selfcheck():
    spec = {'span': [0, 100], 'times': [10.0, 20.0, 30.0]}
    assert score([10.0, 20.0, 30.0], spec)[0] == 1
    assert score([10.0, 10.01, 10.02], spec)[1] == 1, 'one truth must not match three hits'
    assert score([50.0], spec)[0] == 0


if __name__ == '__main__':
    selfcheck()
    hits = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'output/hits.json'))
    v, n, nh, nt, fl, p95 = score(hits, json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'frozen/truth_dev.json')))
    print(f'F1 {v:.1%}   ({n} matched, {nh} hits, {nt} true moments)   floor {fl:.1%}, 95th percentile {p95:.1%}')
