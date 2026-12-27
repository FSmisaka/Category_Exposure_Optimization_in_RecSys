"""Compare observed mix diversity and matched, conditional diversity across logs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import comb

if __package__:
    from .run import HERE, POLICIES, REFERENCE, TEN, counts_by_user, group_counts, profiles
else:
    from run import HERE, POLICIES, REFERENCE, TEN, counts_by_user, group_counts, profiles


def read_counts(data):
    with np.load(data / 'small.npz') as z:
        users = z['users']
    with np.load(data / 'logs/42/uniform.npz') as z:
        owners, groups, categories = z['owners'], z['groups'], z['categories']
    assert len(users) == 1411 and len(np.unique(users)) == len(users)
    assert np.array_equal(groups, [REFERENCE['groups'][k] for k in categories])
    near = profiles(data, categories, users, owners)
    totals = np.asarray(near @ np.bincount(owners, minlength=near.shape[1]))
    counts = {}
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
        local, joint = counts_by_user(owners, near, group_counts(groups, items))
        np.testing.assert_array_equal(totals, joint.sum(axis=1))
        np.testing.assert_allclose((local[:, :, 1:] >= 5).mean(), job['supported'],
                                   atol=1e-12, rtol=0)
        counts[seed, policy] = local, joint
    assert len(counts) == 15
    return counts


def expected_distinct(total, frequency, size):
    """Inclusion probability of each mix in a draw without replacement."""
    return 1.0 - comb(total - frequency, size) / comb(total, size)


def conditional(local, joint, minimum):
    # For fixed group g and count k, full mixes correspond one-to-one to
    # configurations of the other four groups. Ignore unobserved mixes.
    u, mix = np.nonzero(joint)
    freq = joint[u, mix]
    sizes = (5, 10, 20, 50)
    result = {n: np.zeros_like(local, dtype=float) for n in sizes}
    for g in range(5):
        k = TEN[mix, g]
        cap = minimum[u, g, k]
        total = local[u, g, k]
        for n in sizes:
            keep = (cap >= n) & (k > 0) & (k < 10)
            p = expected_distinct(total[keep], freq[keep], n)
            result[n][:, g] = np.bincount(11*u[keep] + k[keep], weights=p,
                                           minlength=len(local)*11).reshape(-1, 11)
    for n in sizes:
        valid = (minimum >= n)
        valid[:, :, [0, 10]] = False
        assert np.all(result[n][valid] >= 1 - 1e-8)
        assert np.all(result[n][valid] <= n + 1e-8)
        for seats in ('1-9', '3'):
            mask = valid if seats == '1-9' else valid & (np.arange(11) == 3)
            if not mask.any():
                continue
            yield dict(draw=n, seats=seats, cells=mask.sum(), users=mask.any(axis=(1, 2)).sum(),
                       distinct=result[n][mask].mean())


def save(out, name, rows):
    with (out / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(data, out):
    counts = read_counts(data)
    # Use exactly the same user/group/count cells across all policies and seeds.
    minimum = np.minimum.reduce([local for local, _ in counts.values()])
    overall, matched = [], []
    for (seed, policy), (local, joint) in counts.items():
        overall.append(dict(seed=seed, policy=policy,
                            local=(local > 0).sum(axis=2).mean(),
                            local_positive=(local[:, :, 1:] > 0).sum(axis=2).mean(),
                            joint=(joint > 0).sum(axis=1).mean()))
        for row in conditional(local, joint, minimum):
            matched.append(dict(seed=seed, policy=policy, **row))
    out.mkdir(parents=True, exist_ok=True)
    save(out, 'diversity.csv', overall)
    save(out, 'matched.csv', matched)
    for kind in ('local', 'local_positive', 'joint'):
        show(overall, kind)
    for n in (5, 10, 20, 50):
        for seats in ('1-9', '3'):
            subset = [r for r in matched if r['draw'] == n and r['seats'] == seats]
            print(n, seats, subset[0]['cells'], 'cells', subset[0]['users'], 'users')
            show(subset, 'distinct')


def show(rows, key):
    a = np.array([[r[key] for r in sorted(rows, key=lambda x: x['seed']) if r['policy'] == p]
                  for p in POLICIES])
    assert a.shape == (3, 5)
    m = a.mean(axis=1)
    print(key, m.round(5), 'index', (100*m/m[0]).round(3),
          'decreasing seeds', (np.diff(a, axis=0) < 0).all(axis=0).sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parents[2] / 'results/kuairec_big')
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    main(args.data, args.out)
