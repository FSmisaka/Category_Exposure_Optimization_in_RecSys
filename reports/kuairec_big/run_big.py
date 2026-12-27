"""Train the team baselines on Big and evaluate fixed Small lists. Smoke never scores test."""
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from src.config import MODELS
from src.config.common import TRAINING
from src.data.exposure import PRESETS
from src.train.data import TrainHistory,fit_vocab,vocab_sizes,prepare,Slates
from src.train.trainer import train_one
from src.models import MODEL_CLASSES
from src.evaluation.user_pool import Pool,rank_metrics,base_scores
from src.evaluation.mdp2_ranking import evaluate_targets,choose_weight,guided_positions
from src.models.mdp2 import fit_forest

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)

def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def frame(d):
    n=len(d['owners'])
    return pd.DataFrame(dict(user_id=d['owners'].repeat(10),video_id=d['items'].ravel(),
        category_id=d['categories'][d['items'].ravel()],reward=d['reward'].ravel(),
        slate_id=np.arange(n).repeat(10), timestamp_ms=d['event'].ravel(),
        slate_timestamp_ms=d['time'].repeat(10)))

def get_pool(name):
    with np.load('small.npz') as z:
        mask=z['split']==int(name=='test')
        ids=z['items'][mask].astype(np.int64)
        users=z['users'][mask].astype(np.int64)
        y=z['reward'][mask]
    assert ids.shape==((706 if name=='test' else 705),1000)
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    # Static warm-user evaluation. All train slates precede these queries.
    return Pool(users,np.full(len(users),10**12,dtype=np.int64),ids,y)

def validation_slates(pool,catalog,vocab,history,length):
    # Split validation items into tens only to batch log loss. Each gets the same Big-only history.
    size=pool.ids.shape[1]
    df=pd.DataFrame(dict(user_id=pool.user.repeat(size),video_id=pool.ids.ravel(),
        category_id=catalog.to_numpy()[pool.ids.ravel()],reward=pool.reward.ravel(),
        slate_timestamp_ms=pool.time.repeat(size)))
    return prepare(df,vocab,10,length,history)

def forest(d,out,mode,methods):
    users=d['owners']
    X=d['features'][users]
    T=np.stack([(d['groups'][d['items']]==g).mean(1) for g in range(5)],1)
    Y=d['reward'].mean(1)
    ev=d['features']
    targets={'mean':np.broadcast_to(T.mean(0),(len(ev),5)).copy()}
    for method in methods:
        if mode=='smoke':
            idx=np.random.default_rng(42).permutation(len(X))[:2500]
            trees,depth=1,1
        else:
            idx=slice(None)
            trees,depth=10,2
        targets[method]=fit_forest(X[idx],T[idx],Y[idx],ev,method=method,
            source_dir=Path('MDPP_Forest-main'),output_dir=out/'forests'/method,
            trees=trees,depth=depth,min_size=1,seed=42)
    return targets

def test_eval(dest,pools,scores,d,targets,users):
    groups={k:d['groups'][p.ids] for k,p in pools.items()}
    rows,paired,selected,shares,grid=evaluate_targets(pools,scores,groups,users,targets)
    pool=pools['test']
    # Check membership, uniqueness and per-user metrics against the unsorted candidate pool.
    order=np.argsort(pool.ids,axis=1)
    ids=np.take_along_axis(pool.ids,order,axis=1)
    y=np.take_along_axis(pool.reward,order,axis=1)
    discounts=1/np.log2(np.arange(2,12))
    positives=y.sum(1)
    ideal=np.r_[0.,discounts.cumsum()][positives.clip(max=10)].clip(min=1)
    for name,picks in selected.items():
        assert picks.shape==(len(ids),10) and (np.diff(np.sort(picks,axis=1),axis=1)>0).all()
        pos=np.stack([np.searchsorted(row,sel) for row,sel in zip(ids,picks)])
        assert np.array_equal(np.take_along_axis(ids,pos,axis=1),picks)
        hits=np.take_along_axis(y,pos,axis=1)
        np.testing.assert_allclose(np.stack([hits.sum(1)/positives.clip(min=1),
            (hits*discounts).sum(1)/ideal]),paired[name],rtol=0,atol=1e-13)
    np.savez_compressed(dest/'paired.npz',user=pool.user,**paired)
    np.savez_compressed(dest/'selected.npz',user=pool.user,**selected)
    np.savez_compressed(dest/'shares.npz',user=pool.user,**shares)
    return dict(rows=rows,grid=grid,base=paired['baseline'].mean(1).tolist())

def run(a):
    torch.set_num_threads(2)
    device=torch.device(a.device)
    if device.type=='cuda':
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    src=Path('logs')/str(a.seed)
    manifest=json.loads((src/'manifest.json').read_text())
    assert manifest['seed']==a.seed
    assert sha('small.npz')==json.loads(Path('sources.json').read_text())['files']['small.npz']
    root=Path(a.output)/a.mode/str(a.seed)
    root.mkdir(exist_ok=True,parents=True)
    runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
        python=platform.python_version(),gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
        mode=a.mode,seed=a.seed,script=sha(__file__),small=sha('small.npz'),team=sha('team.zip'))
    print(runtime,flush=True)
    summary=[]
    for exp in a.exposures:
        path=src/(exp+'.npz')
        assert sha(path)==manifest['logs'][exp]['sha256']
        d=arrays(path)
        epath=root/exp
        epath.mkdir(exist_ok=True)
        start=time.perf_counter()
        targets=forest(d,epath,a.mode,a.methods)
        print(exp,'forest seconds',round(time.perf_counter()-start,2),flush=True)
        train=frame(d)
        vocab=fit_vocab(train)
        history=TrainHistory(train,vocab['video_id'])
        catalog=pd.Series(d['categories'])
        index=pd.Index(np.arange(len(d['features'])))
        val=get_pool('validation')
        assert set(val.user)<=set(vocab['user_id'])
        for model in a.models:
            dest=epath/model
            dest.mkdir(exist_ok=True)
            hp=dict(TRAINING)
            length=MODELS[model].history_length
            info=dict(**runtime,model=model,exposure=exp,logs=sha(path),arch=MODELS[model].architecture,
                train=hp,methods=a.methods)
            if a.mode=='smoke':hp['epochs']=1
            info=json.loads(json.dumps(info))
            if (dest/'metrics.json').exists():
                old=json.loads((dest/'metrics.json').read_text())
                if old['spec']!=info:raise ValueError('Use a fresh --output for a different environment or configuration')
                if sha(dest/'best.pt')!=old['checkpoint']:raise ValueError('Checkpoint changed')
                summary.append(old)
                continue
            started=time.perf_counter()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            ds=prepare(train,vocab,10,length,history)
            if a.mode=='smoke':
                ii=torch.randperm(len(ds),generator=torch.Generator().manual_seed(42))[:4096]
                ds=Slates(*(v[ii] for v in (ds.fields,ds.rewards,ds.history,ds.negatives)))
            vd=validation_slates(val,catalog,vocab,history,length)
            print('training',exp,model,len(ds),flush=True)
            weights,fit=train_one(model,ds,vd,vocab,hp,device)
            train_sec=time.perf_counter()-started
            assert np.isfinite(fit['validation_log_loss'])
            torch.save(dict(state_dict=weights,vocab=vocab,spec=info),dest/'best.pt')
            # Reuse the team CPU scorer so ties follow the existing float/ID ordering.
            net=MODEL_CLASSES[model](vocab_sizes(vocab),**MODELS[model].architecture).eval()
            net.load_state_dict(weights)
            pools={'validation':val}
            if a.mode=='full':pools['test']=get_pool('test')
            scores={}
            diagnostics={}
            for split,pool in pools.items():
                assert set(pool.user)<=set(vocab['user_id'])
                s=base_scores(model,net,pool,vocab,catalog,history)
                np.save(dest/(split+'.npy'),s)
                scores[split]=s
                ix=np.argsort(-s,axis=1,kind='stable')[:,:11]
                top=np.take_along_axis(s,ix,axis=1)
                cold=~np.isin(pool.ids,vocab['video_id'])
                diagnostics[split]=dict(oov=float(cold.mean()),cutoff_tie=float((top[:,9]==top[:,10]).mean()),
                    oov_top10=float(np.take_along_axis(cold,ix[:,:10],axis=1).mean()))
            if a.mode=='full':
                result=test_eval(dest,pools,scores,d,targets,index)
            else:
                # Validate a single fixed adjustment on validation only, without test selection.
                order=np.argsort(-scores['validation'],axis=1,kind='stable')
                s,y,g=[np.take_along_axis(x,order,axis=1) for x in
                    (scores['validation'],val.reward,d['groups'][val.ids])]
                for name,target in targets.items():
                    ix=guided_positions(s,g,target[val.user],.005)
                    assert np.isfinite(np.stack(rank_metrics(np.take_along_axis(y,ix,1),y))).all()
                result={'ran_validation_rerank':list(targets),'test_scored':False}
            detail=dict(spec=info,fit=fit,diagnostics=diagnostics,train_seconds=train_sec,slates=len(ds),
                peak_mb=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
                checkpoint=sha(dest/'best.pt'),**result)
            save(dest/'metrics.json',detail)
            summary.append(detail)
            print(exp,model,'done',round(train_sec,2),diagnostics,flush=True)
        save(root/'summary.json',summary)
    assert len(summary)==len(a.models)*len(a.exposures)
    save(Path(a.output)/(a.mode+'_'+str(a.seed)+'.json'),summary)
    print('complete',len(summary))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['smoke','full'],default='smoke')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--models',nargs='+',choices=MODELS,default=['deepfm','sasrec'])
    p.add_argument('--methods',nargs='+',choices=['NL','FC'],default=['NL','FC'])
    p.add_argument('--exposures',nargs='+',choices=PRESETS,default=list(PRESETS))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--output',default='results_big')
    run(p.parse_args())
