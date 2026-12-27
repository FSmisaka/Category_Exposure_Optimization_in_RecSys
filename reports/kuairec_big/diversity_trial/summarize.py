"""Pair all four rerankers within each test user, seed and frozen model."""
import numpy as np
import pandas as pd
from fit import SEEDS, ROOT, LEVELS
from evaluate import MODELS, METHODS, BACKENDS, OUT


def summarize():
    d = pd.read_csv(OUT/'design.csv')
    print(d.groupby('level',sort=False).mean().T)
    print('max imbalance',d.share_diff_pp.max(),d.dose_tv_pp.max())
    assert (d.pivot(index='seed', columns='level',values='joint')[list(LEVELS)].diff(axis=1).iloc[:,1:]<0).all().all()
    s = pd.read_csv(OUT/'scores.csv')
    paired = np.load(ROOT/'paired.npy')
    np.testing.assert_allclose(paired.mean(-1),s[['gain','fixed_gain']],atol=1e-10)
    index = pd.MultiIndex.from_product([SEEDS,LEVELS,BACKENDS,MODELS,METHODS],
                                      names=['seed','level','backend','model','method'])
    assert index.equals(pd.MultiIndex.from_frame(s[index.names]))
    data = paired.reshape(5,3,2,4,4,2,706)
    diffs = data[:,:,:,:,:2].mean(4) - data[:,:,:,:,2:].mean(4)
    # Same bootstrap draws across levels, algorithms, rankings and models.
    # Keep all four fixed backbones. Sample users and seeds independently.
    rng = np.random.default_rng(42)
    sw = rng.multinomial(5,np.full(5,.2),size=5000)/5
    uw = rng.multinomial(706,np.full(706,1/706),size=5000)/706
    rows = []
    for b, backend in enumerate(BACKENDS):
        for k, tuning in enumerate(('retuned','fixed')):
            delta = diffs[:,:,b,:,k,:].mean(2)
            gap = delta.mean((0,2))
            change = delta[:,0]-delta[:,2]
            boot = ((sw@change)*uw).sum(1)
            a,z = np.quantile(boot,[.025,.975])
            print(backend,tuning,'high to low',gap.round(3),'drop',change.mean(),a,z)
            print('high minus low by seed',change.mean(1).round(3))
            rows.append(dict(backend=backend,tuning=tuning,**dict(zip(LEVELS,gap)),
                             high_minus_low=change.mean(),low95=a,high95=z,
                             seeds_decreased=(change.mean(1)>0).sum()))
        # Figures A and B: average seeds before comparing backbones.
        g = data[:,:,b,:,:,0,:].mean((0,4))
        assert g.shape == (3,4,4)
        print('by method (NL FC MTEF EHG)',g.mean(1).round(3))
        print('both beat both',(g[:,:,:2].min(2)>g[:,:,2:].max(2)).sum(1))
        print('median paired leads',np.median(g[:,:,:2,None]-g[:,:,None,2:],axis=1).round(3))
        print('by backbone',diffs[:,:,b,:,0].mean((0,3)).round(3))
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    pooled = []
    # Average over the two frozen score sources within each seed, not as
    # independent replicates. Retain paired model and user comparisons.
    for k, tuning in enumerate(('retuned', 'fixed')):
        mean = data[:,:,:,:,:,k,:].mean(axis=(2,3))
        uplift = mean[:,:,2:].mean(axis=2)
        for label, delta in [('MDP2',mean[:,:,:2].mean(axis=2)-uplift),
                             ('NL',mean[:,:,0]-uplift),('FC',mean[:,:,1]-uplift)]:
            diff = delta[:,0]-delta[:,2]
            low, high = np.quantile(((sw@diff)*uw).sum(1),[.025,.975])
            pooled.append(dict(tuning=tuning, method=label,
                               **dict(zip(LEVELS,delta.mean(axis=(0,2)))),
                               high_minus_low=diff.mean(),low95=low,high95=high,
                               seeds_decreased=(diff.mean(axis=1)>0).sum()))
    pd.DataFrame(pooled).to_csv(OUT/'pooled.csv',index=False)


if __name__ == '__main__':
    summarize()
