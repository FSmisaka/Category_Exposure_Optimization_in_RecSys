"""Paired interventions on Uniform logs. Run from results/kuairec_big."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path('diversity_trial')
LEVELS = ('high', 'medium', 'low')
SEEDS = (42, 71, 103, 137, 211)
TREES = 5


def load(seed):
    folder = Path('logs') / str(seed)
    path = folder / 'uniform.npz'
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['logs']['uniform']['sha256']
    with np.load(path) as z:
        return {k:z[k] for k in ('owners','items','features','groups','categories','reward')}


def subsamples(owners, counts, seed):
    # Shuffle within each user, then form disjoint blocks of up to five slates.
    rng = np.random.default_rng([seed, 406])
    order = np.lexsort((rng.random(len(owners)), owners))
    uid, start, n = np.unique(owners[order], return_index=True, return_counts=True)
    offset = np.arange(len(owners)) - np.repeat(start, n)
    starts = np.flatnonzero(offset % 5 == 0)
    width = np.diff(np.r_[starts, len(order)])
    block = order[starts[:, None] + np.arange(5) % width[:, None]]
    rows = np.arange(len(block))
    high = block[:, 0]
    assert len(np.unique(high)) == len(rows)
    assert np.array_equal(np.unique(owners[high]), uid)
    cells = counts + np.arange(5)*11
    def dose_hist(ix):
        return np.bincount(cells[ix].ravel(), minlength=55)
    reference = dose_hist(high)
    # Assign each full mix a random priority, unrelated to user or reward.
    # Calibrate priorities to the same five marginal seat-count histograms.
    codes = counts[:, :4] @ (11**np.arange(4))
    priority = rng.random(11**4)
    yield LEVELS[0], np.sort(high)
    for level, k in zip(LEVELS[1:], (2, 5)):
        choices = block[:, :k]
        # Small jitter permits fractionally selecting a mix on the margin.
        score = priority[codes[choices]] + rng.uniform(-.015, .015, choices.shape)
        dose = cells[choices]
        penalty = np.zeros(55)
        best = np.inf
        for iteration in range(65):
            ix = choices[rows, (score-penalty[dose].sum(2)).argmax(axis=1)]
            delta = dose_hist(ix)-reference
            loss = np.sum(abs(delta))
            if loss < best:
                best, chosen = loss, ix.copy()
            penalty += (.32 / (1+iteration/12)**.8) * delta / reference.clip(min=30)
        assert len(np.unique(chosen)) == len(high)
        assert np.array_equal(owners[chosen], owners[high])
        yield level, np.sort(chosen)


def run(seed, design_only):
    from swap_coverage.run import profiles, counts_by_user, group_counts
    d = load(seed)
    owners = d['owners']
    counts = group_counts(d['groups'], d['items'])
    with np.load('small.npz') as z:
        neighbors = profiles(Path('.'), d['categories'], z['users'], owners)
    start = time.monotonic()
    for level, ix in subsamples(owners, counts, seed):
        folder = ROOT / str(seed) / level
        folder.mkdir(parents=True,exist_ok=True)
        c = counts[ix]
        loc, joint = counts_by_user(owners[ix], neighbors, c)
        hist = np.stack([np.bincount(x, minlength=11) for x in c.T])/len(c)
        if level == 'high':
            ref, h = c.mean(0), hist
        info = dict(seed=seed, level=level, n=len(ix), owners=len(np.unique(owners[ix])),
                    local=(loc>0).sum(2).mean(), joint=(joint>0).sum(1).mean(),
                    share_diff_pp=np.max(abs(c.mean(0)-ref))*10,
                    dose_tv_pp=np.max(abs(hist-h).sum(1))*50,
                    hit_rate=d['reward'][ix].mean())
        print(info,flush=True)
        (folder/'design.json').write_text(json.dumps(info))
        np.save(folder/'rows.npy',ix)
        if design_only:
            continue
        from src.models.mdp2 import fit_forest
        for method in ('NL','FC'):
            target = fit_forest(d['features'][owners[ix]], c/10., d['reward'][ix].mean(1),
                                d['features'], method=method, source_dir=Path('MDPP_Forest-main'),
                                output_dir=folder/method,trees=TREES, depth=2,seed=42)
            print(seed, level, method, target.mean(0), round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seeds',type=int,nargs='+')
    p.add_argument('--design-only',action='store_true')
    a=p.parse_args()
    for seed in a.seeds:
        run(seed,a.design_only)
