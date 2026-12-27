"""Reuse Big -> Small full-run logs and frozen validation/test scores. Run at deployment root under Linux."""
import os, tempfile, csv, zipfile, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd, scipy, torch
from scipy import sparse
from run_big import get_pool, frame, arrays
from src.data.datasets import primary_category
from src.config.UpliftRec import FIT, WEIGHT_GRIDS
from src.models.UpliftRec import UpliftRec, history_groups, reranked_positions
from src.evaluation.user_pool import evaluate_scores
from verify_all import SEEDS, EXPOSURES, MODELS, GRID, sha, read, dump, test_data
from itertools import product
out=Path('uplift_big')
def prepare(folder):
    global features, mapping, catalog, pools, measure, team, small
    for f,h in read('sources.json')['files'].items(): assert sha(f)==h
    team,small=sha('team.zip'),sha('small.npz')
    with zipfile.ZipFile('team.zip') as z:
        for name in z.namelist():
            if name.startswith('src/') and name.endswith('.py'):
                assert Path(name).read_bytes().replace(b'\r\n',b'\n')==z.read(name).replace(b'\r\n',b'\n'),name
    assert all(list(g)==GRID for g in WEIGHT_GRIDS.values())
    with np.load('big.npz') as z:
        hist=z['history']
        u=z['u'][hist].astype(int); v=z['v'][hist].astype(int)
        U=int(z['u'].max())+1
    assert len(u)==2575242
    tags=pd.read_csv('item_categories.csv').set_index('video_id').sort_index().feat.map(primary_category)
    assert np.array_equal(tags.index,np.arange(len(tags)))
    cat,keys=pd.factorize(tags,sort=True)
    C=len(keys)
    x=np.bincount(cat[v]+u*C,minlength=U*C).reshape(U,C)
    totals=x.sum(1)
    h=x/totals[:,None].clip(min=1)
    h[totals==0]=1/C
    sparse.save_npz(folder/'interaction_counts.npz',sparse.csr_matrix((np.ones(len(u),int),(u,v)),shape=(U,len(tags))))
    sparse.save_npz(folder/'category_preferences.npz',sparse.csr_matrix(h))
    pd.DataFrame(dict(user_id=np.arange(U))).to_csv(folder/'users.csv',index=False)
    pd.DataFrame(dict(category_id=keys,history_count=x.sum(0))).to_csv(folder/'categories.csv',index=False)
    tags.rename('category_id').to_csv(folder/'items.csv')
    mapping=history_groups(folder)
    labels=np.array([mapping[str(k)] for k in keys])
    catalog=labels[cat]
    features=np.column_stack([h[:,labels==i].sum(1) for i in range(5)]+[np.log1p(totals)])
    pools={k:get_pool(k) for k in ['validation','test']}
    uid,ids,measure=test_data(Path('small.npz'))
    assert np.array_equal(uid,pools['test'].user) and np.array_equal(ids,pools['test'].ids)
    print('Ready',U,C,mapping,flush=True)

def run(job, models=MODELS, scores_root=Path('results_big/full')):
    seed,exp=job
    start=time.time()
    try:
        src=Path('logs')/str(seed)
        path=src/(exp+'.npz')
        manifest=read(src/'manifest.json')
        log=sha(path)
        assert manifest['groups']==mapping and manifest['logs'][exp]['sha256']==log
        d=arrays(path)
        assert np.array_equal(d['groups'],catalog) and np.array_equal(features,d['features'])
        assert d['items'].shape==(158032,10)
        dest=out/str(seed)/exp
        dest.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            folder=Path(tmp)
            for f in common.iterdir(): (folder/f.name).symlink_to(f.resolve())
            df=frame(d)
            df['position']=np.tile(np.arange(1,11),len(df)//10)
            dump(folder/'metadata.json',dict(build_id=log,top_n=10))
            dump(folder/'split_metadata.json',dict(source_build_id=log,splits=dict(train=len(df))))
            df.to_csv(folder/'train.csv.gz',index=False,compression=dict(method='gzip',compresslevel=1))
            del df,d
            response=UpliftRec.fit(folder,category_groups=mapping,**FIT)
        ids=np.union1d(pools['validation'].user,pools['test'].user)
        rates,support=map(np.stack,zip(*(response.estimate_response(uid) for uid in ids)))
        np.savez_compressed(dest/'response.npz',users=ids,rates=rates,support=support,groups=np.array(response.categories))
        curves={}
        for k,p in pools.items():
            g=response.candidate_groups(p.ids)
            assert np.array_equal(np.array(response.categories)[g],catalog[p.ids])
            curves[k]=(rates[np.searchsorted(ids,p.user)],g)
        print('Fitted',job,round(time.time()-start,2),flush=True)
        for model in models:
            srcdir=scores_root/str(seed)/exp/model
            old=read(srcdir/'metrics.json')
            spec=old['spec']
            assert (spec['seed'],spec['exposure'],spec['model'],spec['mode'],spec['logs'],spec['team'],spec['small'])==(seed,exp,model,'full',log,team,small)
            assert old['checkpoint']==sha(srcdir/'best.pt')
            scores={k:np.load(srcdir/(k+'.npy')) for k in pools}
            assert all(s.shape==pools[k].ids.shape and np.isfinite(s).all() for k,s in scores.items())
            rows,paired,chosen=evaluate_scores(pools,curves,scores)
            order=np.argsort(-scores['test'],axis=1,kind='stable')
            r,g=curves['test']
            s,g,vid=[np.take_along_axis(a,order,1) for a in (scores['test'],g,pools['test'].ids)]
            picks={'baseline':vid[:,:10],'user':paired['user']}
            with np.load(srcdir/'selected.npz') as z:
                for k in picks: assert np.array_equal(picks[k],z[k])
            np.testing.assert_allclose(paired['baseline'].mean(1),old['base'],rtol=0,atol=1e-13)
            for method,c in chosen.items():
                _,ix=next(reranked_positions(s,g,r,method,[c['alpha']]))
                picks[method]=np.take_along_axis(vid,ix,1)
                if not c['alpha']: assert np.array_equal(picks[method],picks['baseline'])
                np.testing.assert_allclose(measure(picks[method]),paired[method],rtol=0,atol=1e-13)
            target=dest/model
            target.mkdir(exist_ok=True)
            np.savez_compressed(target/'selected.npz',**picks)
            np.savez_compressed(target/'paired.npz',**paired)
            dump(target/'metrics.json',dict(seed=seed,exposure=exp,model=model,log=log,checkpoint=old['checkpoint'],
                scores={k:sha(srcdir/(k+'.npy')) for k in scores},rows=rows,chosen=chosen))
        print('OK',job,round(time.time()-start,2),flush=True)
        return dict(seed=seed,exposure=exp,models=models,status='ok',seconds=time.time()-start,
                    supported=float(np.isfinite(rates[:,:,1:]).mean()))
    except Exception:
        print(job,traceback.format_exc(),flush=True)
        return dict(seed=seed,exposure=exp,models=MODELS,status='failed',error=traceback.format_exc())

if __name__=='__main__':
    start=time.time()
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True)
    jobs=list(product(SEEDS,EXPOSURES))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        common=Path(tmp)
        prepare(common)
        with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',10))) as pool:
            results=pool.map(run,jobs,chunksize=1)
    status=dict(jobs=results,team=team,small=small,script=sha(__file__),fit=FIT,grid=WEIGHT_GRIDS,
                versions=[np.__version__,pd.__version__,scipy.__version__,torch.__version__],groups=mapping,seconds=time.time()-start)
    dump(Path('up_manifest.json'),status)
    assert all(r['status']=='ok' for r in results)
    for seed in SEEDS:
        records=[]
        with open(f'up{seed}.csv','w',newline='') as stream:
            w=csv.writer(stream)
            w.writerow(['exposure','model','method','user']+[f'i{i}' for i in range(1,11)])
            for exp,m in product(EXPOSURES,MODELS):
                folder=out/str(seed)/exp/m
                records.append(read(folder/'metrics.json'))
                with np.load(folder/'selected.npz') as z:
                    for k in WEIGHT_GRIDS:
                        w.writerows([exp,m,k,u,*a] for u,a in zip(z['user'],z[k]))
        dump(Path(f'up{seed}.json'),records)
    print('Verified and exported',len(jobs)*len(MODELS),'pairs of rerankers in',time.time()-start,flush=True)
