"""Check downloaded lists against the original Small labels, then pair by user before bootstrap."""
import sys
from pathlib import Path
from itertools import product
import numpy as np, pandas as pd
from verify_all import SEEDS, EXPOSURES, MODELS, GRID, test_data, read, sha
root=Path(__file__).resolve().parent
old=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else root.parent/'full120'
small=Path(sys.argv[1]).resolve()
manifest=read(root/'up_manifest.json')
assert sha(small)==manifest['small'] and manifest['script']==sha(root/'uplift_big.py')
for line in (root/'up_hashes.txt').read_text().splitlines():
    digest,fn=line.split()
    assert sha(root/fn)==digest,fn
assert len(manifest['jobs'])==15 and {(j['seed'],j['exposure']) for j in manifest['jobs'] if j['status']=='ok' and j['models']==MODELS}==set(product(SEEDS,EXPOSURES))
uid,ids,measure=test_data(small)
methods=['baseline','mtef','ehg','mean_guided','NL_guided','FC_guided']
metrics=['Recall','NDCG']
allvals=[]; rows=[]
def lists(path):
    df=pd.read_csv(path)
    assert not df.duplicated(['exposure','model','method','user']).any()
    return dict(tuple((k,v.to_numpy()[:,3:].astype(int))) for k,v in df.groupby(['exposure','model','method'],sort=False))
for seed in SEEDS:
    prev=read(old/f'full{seed}.json')
    prev={(r['spec']['exposure'],r['spec']['model']):r for r in prev}
    current=read(root/f'up{seed}.json')
    assert len(prev)==len(current)==24 and {(r['exposure'],r['model']) for r in current}==set(product(EXPOSURES,MODELS))
    original=lists(old/f'lists{seed}.csv')
    extra=lists(root/f'up{seed}.csv')
    assert set(extra)==set(product(EXPOSURES,MODELS,['mtef','ehg']))
    for item in current:
        exp,m=item['exposure'],item['model']
        a=prev[exp,m]
        assert seed==item['seed']==a['spec']['seed'] and item['checkpoint']==a['checkpoint']
        assert item['log']==a['spec']['logs'] and manifest['team']==a['spec']['team'] and manifest['small']==a['spec']['small']
        stats={r['method']:r for r in item['rows']+a['rows']}
        values=[]
        for k in methods:
            mat=(extra if k in ('mtef','ehg') else original)[exp,m,k]
            assert np.array_equal(mat[:,0],uid)
            picks=mat[:,1:]
            v=measure(picks)
            r=stats[k]
            np.testing.assert_allclose(v.mean(1),[r['recall10'],r['ndcg10']],rtol=0,atol=1e-13)
            if k=='baseline':
                base=v; basep=picks
                np.testing.assert_allclose(base.mean(1),a['base'],rtol=0,atol=1e-13)
            else:
                grid=item['chosen'][k]['grid'] if k in item['chosen'] else a['grid'][k]
                assert [t['alpha'] for t in grid]==GRID
                assert max(grid,key=lambda t:(t['ndcg10'],-t['alpha']))['alpha']==r['alpha']
                if r['alpha']==0: assert np.array_equal(picks,basep)
            s=v.mean(1)*1000
            d=(v-base).mean(1)*1000
            rows.append([seed,exp,m,k,r['alpha'],*s,*d,(picks!=basep).any(1).mean(),
                         (np.sort(picks,1)!=np.sort(basep,1)).any(1).mean()])
            values.append(v)
        allvals.append(values)
    print('Verified seed',seed,flush=True)
df=pd.DataFrame(rows,columns=['seed','exposure','model','method','alpha','Recall','NDCG','dRecall','dNDCG','ordered_change_rate','set_change_rate'])
df.to_csv(root/'results_x1000.csv',index=False)
for by in ['seed','exposure','model']:
    df.groupby([by,'method'],sort=False)[list(df.columns[5:])].mean().to_csv(root/f'by_{by}_x1000.csv')
table=[]
for metric,exp,k in product(metrics,[*EXPOSURES,'all'],methods):
    part=df[df.method==k]
    if exp!='all':part=part[part.exposure==exp]
    a=part.groupby('model')[('' if k=='baseline' else 'd')+metric].mean().reindex(MODELS)
    table.append([metric,exp,k,*a,a.mean()])
pd.DataFrame(table,columns=['metric','exposure','method',*MODELS,'mean']).to_csv(root/'table5_compare_x1000.csv',index=False)
vals=np.array(allvals)*1000
assert vals.shape==(120,6,2,706)
w=np.random.default_rng(42).multinomial(len(uid),np.full(len(uid),1/len(uid)),size=5000)/len(uid)
intervals=[]
for a,b in [(i,0) for i in range(1,6)]+list(product([4,5],[1,2]))+[(2,1),(1,3),(2,3)]:
    delta=vals[:,a]-vals[:,b]
    users=delta.mean(0)
    ci=np.quantile(w@users.T,[.025,.975],axis=0)
    seeds=delta.mean(2).reshape(5,24,2).mean(1)
    for i,k in enumerate(metrics):
        diffs=delta[:,i].mean(1)
        intervals.append([methods[a],methods[b],k,users[i].mean(),*ci[:,i],seeds[:,i].std(ddof=1),
            (diffs>1e-10).sum(),(abs(diffs)<=1e-10).sum(),(diffs< -1e-10).sum()])
ci=pd.DataFrame(intervals,columns=['method','vs','metric','delta','low95','high95','seed_sd','wins','ties','losses'])
ci.to_csv(root/'paired_x1000.csv',index=False)
print(ci.round(5).to_string(index=False))
print(df.groupby('method')[list(df.columns[5:])].mean().round(6).to_string())
print(pd.crosstab(df.method,df.alpha).to_string())
