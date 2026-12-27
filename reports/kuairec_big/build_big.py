"""Static Big -> Small, 50-to-10 logging. Run from the deployment root."""
import argparse,json,hashlib,time
from multiprocessing import get_context
from pathlib import Path
import numpy as np,pandas as pd
from scipy.cluster.hierarchy import linkage,cut_tree
from src.data.exposure import PRESETS,select_items
from src.data.datasets import primary_category

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def worker(bounds):
    a,b=bounds
    sel=np.empty((b-a,3,10),dtype=np.int16)
    for row in range(a,b):
        start,end=cuts[row]
        videos=vp[start:end]
        categories=cat[videos]
        pref=h[owners[row]]
        for k,weights in enumerate(PRESETS.values()):
            rng=np.random.default_rng([args.seed,row])
            ix,_,_=select_items(categories,pref,g,q[videos],weights,50,10,rng)
            sel[row-a,k]=ix
    return sel

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    out=Path('logs')/str(args.seed)
    out.mkdir(parents=True,exist_ok=True)
    for f,digest in json.loads(Path('sources.json').read_text())['files'].items():
        assert sha(f)==digest
    start=time.time()
    with np.load('big.npz') as z:
        user,vid,y,hist,t=z['u'],z['v'],z['reward'],z['history'],z['delta'].cumsum()
    assert len(user)==10300969 and hist.sum()==2575242
    tags=pd.read_csv('item_categories.csv').set_index('video_id').sort_index().feat.map(primary_category)
    assert (tags.index==np.arange(len(tags))).all()
    cat,keys=pd.factorize(tags,sort=True)
    C=len(keys)
    U=int(user.max())+1
    history=np.bincount(vid[hist],minlength=len(cat))
    q=np.log1p(history)
    x=np.bincount(cat[vid[hist]]+user[hist].astype(np.int64)*C,minlength=U*C).reshape(U,C)
    totals=x.sum(1)
    h=x/totals[:,None].clip(min=1)
    h[totals==0]=1/C
    f=h[totals>0].T.copy()
    f-=f.mean(1,keepdims=True)
    norms=np.linalg.norm(f,axis=1)
    active=norms>1e-12
    labels=np.zeros(C,int)
    labels[active]=cut_tree(linkage(f[active]/norms[active,None],method='ward'),n_clusters=[5]).ravel()
    cc=np.bincount(cat,weights=history)
    labels[~active]=np.argmax(np.bincount(labels[active],weights=cc[active]))
    g=np.log1p(cc)
    features=np.column_stack([h[:,labels==i].sum(1) for i in range(5)]+[np.log1p(totals)])
    vp=vid[~hist]
    tp=t[~hist]
    yp=y[~hist]
    ptr=np.r_[0,np.bincount(user[~hist],minlength=U).cumsum()]
    owners=[];cuts=[]
    for u in range(U):
        n=ptr[u+1]-ptr[u]
        if n<=10:continue
        batches=(n+49)//50
        width,extra=divmod(n,batches)
        offset=ptr[u]
        for j in range(batches):
            end=offset+width+int(j<extra)
            owners.append(u);cuts.append((offset,end))
            offset=end
        assert offset==ptr[u+1]
    owners=np.array(owners,dtype=np.int32)
    cuts=np.array(cuts)
    assert len(owners)==158032
    jobs=[(i,min(len(owners),i+1024)) for i in range(0,len(owners),1024)]
    with get_context('fork').Pool(args.workers) as pool:
        sel=np.concatenate(pool.map(worker,jobs,chunksize=1))
    assert np.all(np.diff(np.sort(sel,axis=2),axis=2)>0)
    results={}
    for k,policy in enumerate(PRESETS):
        ix=cuts[:,0,None]+sel[:,k]
        assert (ix<cuts[:,1,None]).all()
        items=vp[ix]
        assert np.all(np.diff(np.sort(items,axis=1),axis=1)>0)
        dest=out/(policy+'.npz')
        np.savez_compressed(dest,owners=owners,items=items,reward=yp[ix],event=tp[ix],
            time=tp[cuts[:,1]-1],features=features,groups=labels[cat],categories=np.array(keys,dtype=str)[cat])
        results[policy]=dict(slates=len(items),videos=len(np.unique(items)),users=len(np.unique(owners)),sha256=sha(dest))
        print(policy,results[policy],flush=True)
    info=dict(seed=args.seed,groups=dict(zip(map(str,keys),labels.tolist())),seconds=time.time()-start,
              logs=results,builder=sha(__file__),exposure=sha('src/data/exposure.py'))
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
    print('ready',info['seconds'])
