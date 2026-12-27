"""Verify Big -> Small ordered lists, selection, forest predictions and export aggregate scores.

Run from the AutoDL deployment root. No training. For local reconstruction use verify_uplift.py
with the exported test list CSVs and the original small.npz.
"""
from pathlib import Path
from itertools import product
import hashlib, json, time, csv, sys
import numpy as np
import pandas as pd

SEEDS=[42,71,103,137,211]
EXPOSURES=['uniform','preference','preference-popularity']
MODELS='wide_deep dcn deepfm autoint din dien sasrec caser'.split()
GRID=[0,.002,.005,.01,.025,.05,.1,.2,.4,1.]
METHODS=['baseline']+[k+'_'+m for k in ('NL','FC','mean') for m in ('guided','quota')]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False))
    tmp.replace(p)

def test_data(archive):
    with np.load(archive) as z:
        test=z['split']==1
        uid=z['users'][test]
        ids=z['items'][test]
        yy=z['reward'][test]
        assert len(set(uid)&set(z['users'][~test]))==0
    assert ids.shape==(706,1000) and len(np.unique(uid))==706
    ix=np.argsort(ids,axis=1)
    ordered=np.take_along_axis(ids,ix,1)
    y=np.take_along_axis(yy,ix,1)
    assert (np.diff(ordered,axis=1)>0).all()
    disc=1/np.log2(np.arange(2,12))
    pos=y.sum(1)
    ideal=np.r_[0.,disc.cumsum()][pos.clip(max=10)].clip(min=1.)
    def measure(picks):
        assert picks.shape==(len(uid),10) and np.all(np.diff(np.sort(picks,axis=1),axis=1)>0)
        loc=np.stack([np.searchsorted(i,j) for i,j in zip(ordered,picks)])
        assert (loc<1000).all() and np.array_equal(np.take_along_axis(ordered,loc,1),picks)
        hits=np.take_along_axis(y,loc,1)
        return np.stack([hits.sum(1)/pos.clip(min=1),(hits*disc).sum(1)/ideal])
    return uid,ids,measure

def verify_seed(seed):
    root=Path('results_big/full')/str(seed)
    src=Path('logs')/str(seed)
    manifest=read(src/'manifest.json')
    assert manifest['seed']==seed
    archive=Path('small.npz')
    digest=sha(archive)
    uid,ids,measure=test_data(archive)
    summary=read(root/'summary.json')
    assert len(summary)==24 and {(r['spec']['exposure'],r['spec']['model']) for r in summary}==set(product(EXPOSURES,MODELS))
    assert read(root.parent.parent/f'full_{seed}.json')==summary
    if seed==42 and Path('jobs120/pilot42.json').is_file():
        old=read('jobs120/pilot42.json')
        assert len(old)==6 and all(r in summary for r in old)
    script=sha('run_big.py'); team=sha('team.zip')
    rows=[];trees=0
    with open(f'lists{seed}.csv.tmp','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['exposure','model','method','user']+[f'i{i}' for i in range(1,11)])
        for exp in EXPOSURES:
            path=src/(exp+'.npz')
            assert sha(path)==manifest['logs'][exp]['sha256']
            with np.load(path) as d:
                items=d['items'];groups=d['groups']
                assert items.shape==(158032,10)
                freq=np.bincount(items.ravel(),minlength=len(groups))
                assert len(np.unique(d['owners']))==7168
                targets={'mean':np.broadcast_to([(groups[items]==j).mean() for j in range(5)],(len(uid),5))}
            for method in ('NL','FC'):
                dest=root/exp/'forests'/method
                status=read(dest/'manifest.json'); config=read(dest/'spec.json')
                assert status['status']=='completed' and status['completed_trees']==10 and status['fallback_count']==0
                assert config['method']==method and config['trees']==10 and config['max_depth']==2 and config['min_size']==1
                policies=[]
                for i,tree_seed in enumerate(config['tree_seeds']):
                    meta=read(dest/f'tree_{i:03}.json')
                    tree=dest/f'tree_{i:03}.npz'
                    assert meta['seed']==tree_seed and sha(tree)==meta['prediction_sha256']
                    with np.load(tree) as z:policies.append(z['policy'][uid])
                    trees+=1
                with np.load(dest/'forest_prediction.npz') as z:targets[method]=z['policy'][uid]
                np.testing.assert_allclose(np.mean(policies,axis=0),targets[method],rtol=0,atol=1e-13)
                assert (targets[method]>=0).all() and np.allclose(targets[method].sum(1),1)
            for model in MODELS:
                folder=root/exp/model
                result=read(folder/'metrics.json')
                assert result in summary
                spec=result['spec']
                assert spec['mode']=='full' and spec['seed']==seed and spec['small']==digest and spec['team']==team
                assert spec['script']==script and spec['logs']==manifest['logs'][exp]['sha256']
                assert spec['model']==model and spec['exposure']==exp
                assert result['slates']==158032 and sha(folder/'best.pt')==result['checkpoint']
                table={r['method']:r for r in result['rows']}
                assert set(table)==set(METHODS[1:])
                score=np.load(folder/'test.npy')
                assert score.shape==ids.shape and np.isfinite(score).all()
                order=np.argsort(-score,axis=1,kind='stable')
                base_ids=np.take_along_axis(ids,order,1)
                s=np.take_along_axis(score,order,1)
                g=groups[base_ids]
                base_share=np.stack([(g[:,:10]==i).mean(1) for i in range(5)],axis=1)
                diag=result['diagnostics']['test']
                assert np.isclose(diag['cutoff_tie'],(s[:,9]==s[:,10]).mean())
                assert np.isclose(diag['oov'],(freq[ids]==0).mean())
                with np.load(folder/'paired.npz') as pairs,np.load(folder/'selected.npz') as chosen:
                    assert np.array_equal(pairs['user'],uid) and np.array_equal(chosen['user'],uid)
                    for key in METHODS:
                        picks=chosen[key]
                        values=measure(picks)
                        np.testing.assert_allclose(values,pairs[key],atol=1e-13,rtol=0)
                        if key=='baseline':
                            assert np.array_equal(picks,base_ids[:,:10])
                            base=values;reported=result['base'];alpha=0.;tv=0.
                        else:
                            r=table[key];reported=[r['recall10'],r['ndcg10']];alpha=r['alpha']
                            target=targets[key.split('_')[0]]
                            actual=np.stack([(groups[picks]==i).mean(1) for i in range(5)],1)
                            tv=np.abs(actual-target).sum(1).mean()/2
                            assert np.isclose(tv,r['share_tv'])
                            if key.endswith('_guided'):
                                grid=result['grid'][key]
                                assert [trial['alpha'] for trial in grid]==GRID
                                selected=max(grid,key=lambda r:(r['ndcg10'],-r['alpha']))
                                assert selected['alpha']==alpha
                                if key.startswith('mean'):
                                    T=np.stack([(groups[items]==j).mean(1) for j in range(5)],axis=1)
                                    target=np.tile(T.mean(0),(len(uid),1))
                                adjusted=s+alpha*np.take_along_axis(target-base_share,g,axis=1)
                                ix=np.argsort(-adjusted,axis=1,kind='stable')[:,:10]
                                assert np.array_equal(picks,np.take_along_axis(base_ids,ix,axis=1))
                        np.testing.assert_allclose(values.mean(1),reported,atol=1e-13,rtol=0)
                        delta=(values-base)*1000
                        prefix=(exp,model,key)
                        writer.writerows([(*prefix,user,*p) for user,p in zip(uid,picks)])
                        rows.append(dict(seed=seed,exposure=exp,model=model,method=key,alpha=alpha,
                            recall=values[0].mean()*1000,ndcg=values[1].mean()*1000,
                            dr=delta[0].mean(),dn=delta[1].mean(),changed=(picks!=chosen['baseline']).any(1).mean(),
                            cold_selected=(freq[picks]==0).mean(),share_tv=tv,**diag))
    assert trees==60 and len(rows)==168
    Path(f'lists{seed}.csv.tmp').replace(f'lists{seed}.csv')
    pd.DataFrame(rows).to_csv(f'scores{seed}.csv',index=False)
    dump(Path(f'full{seed}.json'),summary)
    print('verified',seed,len(rows),'rows',len(uid),'users',trees,'trees',flush=True)

if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):verify_seed(seed)
