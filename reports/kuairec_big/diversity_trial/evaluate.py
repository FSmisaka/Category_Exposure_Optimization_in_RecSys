"""Refit UpliftRec, tune each method on validation, and replay frozen scores."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import sparse
import torch

from fit import ROOT, LEVELS, SEEDS, TREES, load, subsamples
from swap_coverage.run import group_counts
from src.models.UpliftRec import _weighted_observations, reranked_positions
from src.config.UpliftRec import FIT, WEIGHT_GRID
from src.evaluation.mdp2_ranking import guided_positions
from src.evaluation.user_pool import rank_metrics
from run_big import get_pool

MODELS = ('sasrec', 'caser', 'wide_deep', 'deepfm')
BACKENDS = ('preference', 'preference-popularity')
METHODS = ('NL','FC','mtef','ehg')
CACHE = Path('fc_cross')
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile_tree(d, users):
    with np.load('big.npz') as z:
        mask = z['history']
        u, v = z['u'][mask].astype(int), z['v'][mask]
    _, codes = np.unique(d['categories'], return_inverse=True)
    x = np.bincount(31*u + codes[v], minlength=len(d['features'])*31).reshape(-1,31)
    h = x/x.sum(1,keepdims=True).clip(min=1)
    h[x.sum(1)==0] = 1/31
    h /= np.linalg.norm(h,axis=1,keepdims=True)
    active = np.unique(d['owners'])
    tree = cKDTree(h[active])
    k = FIT['response_neighbors']
    ix = tree.query(h[users], k=k)[1]
    near = sparse.csr_matrix((np.ones(ix.size), (np.repeat(np.arange(len(ix)), k), ix.ravel())),
                             shape=(len(ix),len(active)))
    return active,tree,near


def rates(d, ix, context):
    # Group each slate in memory and reuse the original IPW kernel.
    active,tree,near = context
    g = d['groups'][d['items'][ix]]
    reward = d['reward'][ix]
    u, n = np.unique(d['owners'][ix], return_counts=True)
    assert np.array_equal(active,u)
    size = np.stack([(g==j).sum(1) for j in range(5)],1)
    hits = np.stack([((g==j)*reward).sum(1) for j in range(5)],1)
    r,c = np.nonzero(size)
    owners = np.searchsorted(active,d['owners'][ix][r])
    grouped = pd.DataFrame(dict(size=size[r,c],mean=hits[r,c]/size[r,c]))
    raw, num, den = _weighted_observations(grouped, owners, c, n, 10, 5, tree,
                                          FIT['propensity_neighbors'],FIT['propensity_floor'])
    a,b,w = [(near @ m).toarray().reshape(-1,5,10) for m in (raw,num,den)]
    result = np.full((len(a),5,11),np.nan)
    np.divide(b,w,out=result[:,:,1:],where=a>=FIT['min_slates'])
    return result


def frozen(seed, policy, model, pools, catalog, small, prune=True):
    rel = Path(str(seed))/policy/model
    src = CACHE/'full'/rel
    check = json.loads((CACHE/'controls'/rel/'metrics.json').read_text())
    assert json.loads((src/'metrics.json').read_text())['spec']['small'] == small
    assert (check['seed'],check['exposure'],check['model']) == (seed,policy,model)
    splits = []
    for key,pool in pools.items():
        path = src / (key+'.npy')
        assert sha(path) == check['scores'][key]
        scores = np.load(path)
        order = np.argsort(-scores,axis=1,kind='stable')
        s,g,y = [np.take_along_axis(x,order,1) for x in (scores,catalog[pool.ids],pool.reward)]
        if not prune:
            splits.append((s,g,y,y))
            continue
        # All methods add a constant within each group. Only its top ten can enter.
        keep = np.zeros_like(g,dtype=bool)
        for i in range(5):
            mask = g==i
            keep |= mask & (mask.cumsum(1)<=10)
        assert (keep.sum(1)==50).all()
        splits.append((s[keep].reshape(-1,50),g[keep].reshape(-1,50),y[keep].reshape(-1,50),y))
    return splits


def evaluate(splits, curves, targets, pools, fixed):
    val, test = splits
    result = []
    def ndcg(arrays, positions):
        return rank_metrics(np.take_along_axis(arrays[2],positions,1),arrays[3])[1]
    def trial(method, split, grid):
        arrays = splits[split]
        scores, groups = arrays[:2]
        if method in targets:
            uid = pools['test' if split else 'validation'].user
            it = ((a,guided_positions(scores,groups,targets[method][uid],a)) for a in grid)
        else:
            it = reranked_positions(scores,groups,curves[split],method,grid)
        return {a:ndcg(arrays,ix) for a,ix in it}
    base = rank_metrics(test[2][:,:10],test[3])[1]
    for method in METHODS:
        grid = trial(method,0,WEIGHT_GRID)
        alpha = max(grid,key=lambda a:(grid[a].mean(),-a))
        original = fixed.setdefault(method,alpha)
        scores = trial(method,1,sorted({alpha,original}))
        result.append((method,alpha,original,base,scores[alpha],scores[original]))
    return result


def main():
    torch.set_num_threads(1)
    pools = {k:get_pool(k) for k in ('validation','test')}
    users = np.union1d(*[p.user for p in pools.values()])
    small = sha(Path('small.npz'))
    context = profile_tree(load(42), users)
    # Compare the in-memory fit with a saved full UpliftRec run.
    with np.load('logs/42/preference.npz') as z:
        check = rates(z, slice(None),context)
    with np.load(CACHE/'controls/42/preference/response.npz') as z:
        np.testing.assert_array_equal(users,z['users'])
        np.testing.assert_array_equal(z['groups'],np.arange(5))
        np.testing.assert_allclose(check,z['rates'],atol=1e-12,rtol=0)
    print('UpliftRec response check OK',flush=True)
    records,design,paired = [],[],[]
    for seed in SEEDS:
        d = load(seed)
        counts = group_counts(d['groups'],d['items'])
        hold = {(p,m):frozen(seed,p,m,pools,d['groups'],small)
                for p in BACKENDS for m in MODELS}
        fixed = {key:{} for key in hold}
        for level, ix in subsamples(d['owners'], counts, seed):
            folder = ROOT / str(seed) / level
            np.testing.assert_array_equal(ix,np.load(folder/'rows.npy'))
            info = json.loads((folder/'design.json').read_text())
            design.append(info)
            targets = {}
            for name in ('FC','NL'):
                path = folder/name/'forest_prediction.npz'
                meta = json.loads((folder/name/'manifest.json').read_text())
                assert meta['status']=='completed' and meta['completed_trees']==TREES
                assert meta['fallback_count']==0 and meta['prediction_sha256']==sha(path)
                with np.load(path) as z:
                    targets[name] = z['policy']
            response = rates(d,ix,context)
            curves = [response[np.searchsorted(users,pool.user)] for pool in pools.values()]
            for key, splits in hold.items():
                p,model = key
                scores = evaluate(splits,curves,targets,pools,fixed[key])
                if seed == 42 and key == (BACKENDS[0], MODELS[0]):
                    full = frozen(seed,p,model,pools,d['groups'],small,prune=False)
                    for a,b in zip(scores,evaluate(full,curves,targets,pools,fixed[key].copy())):
                        assert a[:3] == b[:3]
                        np.testing.assert_array_equal(a[3:],b[3:])
                for method,alpha,a0,base,y,y0 in scores:
                    if not alpha:
                        np.testing.assert_array_equal(y,base)
                    records.append(dict(seed=seed,level=level,backend=p,model=model,method=method,
                                        alpha=alpha, fixed_alpha=a0, base=1000*base.mean(),
                                        gain=1000*(y-base).mean(),fixed_gain=1000*(y0-base).mean()))
                    paired.append(1000*np.stack([y-base,y0-base]))
            print(seed,level,'OK',flush=True)
    frame = pd.DataFrame(records)
    assert len(frame)==480 and frame.groupby(['seed','backend','model']).base.nunique().max()==1
    pd.DataFrame(design).to_csv(OUT/'design.csv',index=False)
    frame.to_csv(OUT/'scores.csv',index=False)
    np.save(ROOT/'paired.npy',np.array(paired))


if __name__ == '__main__':
    main()
