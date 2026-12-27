"""Exact coverage of fixed, cross-category single-video swaps. No model fitting."""
import argparse
import csv
import hashlib
import json
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import comb

HERE = Path(__file__).resolve().parent
REFERENCE = json.loads((HERE.parent / 'reference/up_manifest.json').read_text())
POLICIES = ('uniform', 'preference', 'preference-popularity')
PAIRS = list(combinations(range(5), 2))


def profiles(data, categories, users, owners):
    # Match UpliftRec's pre-exposure 31-category profiles and training-user tree.
    with np.load(data / 'big.npz') as z:
        mask = z['history']
        u, v = z['u'][mask].astype(int), z['v'][mask]
    labels, index = np.unique(categories, return_inverse=True)
    assert len(labels) == 31
    x = np.bincount(u * 31 + index[v], minlength=(owners.max()+1)*31).reshape(-1, 31)
    n = x.sum(axis=1)
    h = x / n[:, None].clip(min=1)
    h[n == 0] = 1 / 31
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    active = np.unique(owners)
    k = REFERENCE['fit']['response_neighbors']
    near = active[cKDTree(h[active]).query(h[users], k=k)[1]]
    return sparse.csr_matrix((np.ones(near.size, dtype=np.int32),
                              (np.repeat(np.arange(len(users)), k), near.ravel())),
                             shape=(len(users), len(h)))


def mixes(n):
    return np.array([np.bincount(x, minlength=5)
                     for x in combinations_with_replacement(range(5), n)])


TEN = mixes(10)
NINE = mixes(9)
# Base 11 uniquely codes the first four counts. The last is fixed by the sum.
CODE = np.array([1, 11, 121, 1331, 0])
LOOKUP = np.full(11**4, -1)
LOOKUP[TEN @ CODE] = np.arange(len(TEN))
ENDS = LOOKUP[(NINE @ CODE)[:, None] + CODE]
assert np.array_equal(TEN[ENDS], NINE[:, None, :] + np.eye(5, dtype=int))


def group_counts(groups, items):
    g = groups[items]
    return np.column_stack([(g == i).sum(axis=1) for i in range(5)])


def swap_weights(pool):
    """Keep nine videos and draw two distinct groups for the last slot.

    Each unordered pair represents two equally likely swap directions.
    Count all ways to choose the common nine, then the two remaining videos.
    Normalize separately for each user, conditional on a cross-group swap.
    """
    assert np.all(pool >= 10)
    common = np.ones((len(pool), len(NINE)))
    for g in range(5):
        common *= comb(pool[:, g, None], NINE[:, g])
    weights = []
    for i, j in PAIRS:
        weights.append(common * (pool[:, i, None] - NINE[:, i])
                       * (pool[:, j, None] - NINE[:, j]))
    denom = sum(w.sum(axis=1) for w in weights)
    # Equivalently, choose the two videos first, then keep nine of the rest.
    expected = sum(pool[:, i]*pool[:, j] for i, j in PAIRS) * comb(pool.sum(1)-2, 9)
    np.testing.assert_allclose(denom, expected, rtol=1e-12)
    for w in weights:
        w /= denom[:, None]
    return weights


def counts_by_user(owners, neighbors, counts):
    ids = LOOKUP[counts @ CODE]
    assert np.array_equal(TEN[ids], counts)
    by_owner = sparse.csr_matrix((np.ones(len(ids), dtype=np.int32), (owners, ids)),
                                 shape=(neighbors.shape[1], len(TEN)))
    joint = (neighbors @ by_owner).toarray()
    local = np.stack([np.column_stack([joint[:, TEN[:, i] == k].sum(1)
                                       for k in range(11)]) for i in range(5)], axis=1)
    assert np.all(local.sum(axis=2) == joint.sum(axis=1)[:, None])
    return local, joint


def evaluate(local, joint, weights):
    # Minimum support across both endpoints for each direction of each swap.
    one = np.minimum(local[:, :, :-1], local[:, :, 1:])
    hist = {case: np.zeros((2, 11)) for case in ('pool', 'positive', 'equal')}
    for (i, j), w in zip(PAIRS, weights):
        both = np.minimum(joint[:, ENDS[:, i]], joint[:, ENDS[:, j]]).clip(max=10)
        for target in (i, j):
            k = NINE[:, target]
            single = one[:, target, k].clip(max=10)
            assert np.all(both <= single)
            for idx, obs in enumerate((single, both)):
                x = obs.ravel()
                hist['pool'][idx] += np.bincount(x, w.ravel(), minlength=11)
                hist['equal'][idx] += np.bincount(x, minlength=11)
                hist['positive'][idx] += np.bincount(x, (w * (k > 0)).ravel(), minlength=11)
    for case, table in hist.items():
        for m in ([1, 3, 5, 10] if case == 'pool' else [5]):
            yield case, m, *(table[:, m:].sum(axis=1) / table.sum(axis=1))


def main(data, out):
    with np.load(data / 'small.npz') as z:
        users, candidates = z['users'], z['items']
    assert candidates.shape == (1411, 1000)
    assert np.all(np.diff(np.sort(candidates, axis=1), axis=1) > 0)
    with np.load(data / 'logs/42/uniform.npz') as z:
        owners, groups, categories = z['owners'], z['groups'], z['categories']
    assert np.array_equal(groups, [REFERENCE['groups'][k] for k in categories])
    neighbors = profiles(data, categories, users, owners)
    weights = swap_weights(group_counts(groups, candidates))
    rows = []
    for job in REFERENCE['jobs']:
        seed, policy = job['seed'], job['exposure']
        folder = data / 'logs' / str(seed)
        path = folder / (policy + '.npz')
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['logs'][policy]['sha256']
        with np.load(path) as z:
            assert np.array_equal(z['owners'], owners) and np.array_equal(z['groups'], groups)
            items = z['items']
        assert items.shape == (158032, 10)
        local, joint = counts_by_user(owners, neighbors, group_counts(groups, items))
        check = (local[:, :, 1:] >= 5).mean()
        np.testing.assert_allclose(check, job['supported'], atol=1e-12, rtol=0)
        seen = (joint >= 1).sum(axis=1).mean()
        repeated = (joint >= 5).sum(axis=1).mean()
        for case, threshold, a, b in evaluate(local, joint, weights):
            rows.append(dict(seed=seed, policy=policy, sample=case, minimum=threshold,
                             local=a, joint=b, original_coverage=check,
                             mixes_seen=seen, mixes_seen_5plus=repeated))
        print(seed, policy, 'OK', flush=True)
    assert len(rows) == len({(r['seed'], r['policy'], r['sample'], r['minimum'])
                              for r in rows}) == 90
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'coverage.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for case, m in dict.fromkeys((r['sample'], r['minimum']) for r in rows):
        rates = np.array([[[r['local'], r['joint']] for r in sorted(rows, key=lambda x: x['seed'])
                           if (r['sample'], r['minimum'], r['policy']) == (case, m, p)]
                          for p in POLICIES])
        assert rates.shape == (3, 5, 2)
        means = rates.mean(axis=1)
        print(case, m, 'absolute % | indexed to Uniform')
        print(np.column_stack((100*means, 100*means/means[0])).round(4))
        if case == 'pool' and m == 5:
            print('per-seed retention %')
            print((100*rates/rates[0]).round(3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parents[2] / 'results/kuairec_big')
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    main(args.data, args.out)
