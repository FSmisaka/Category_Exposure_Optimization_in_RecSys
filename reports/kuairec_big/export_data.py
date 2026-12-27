"""Prepare the compact Big training source and copy only the frozen Small evaluation fields."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib,json,sys
import numpy as np
import pandas as pd
raw=Path(sys.argv[1])
ref=json.loads((Path(__file__).parent/'reference/sources.json').read_text())
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()


def frozen_npz_digest(path):
    """Check the reference ZIP host marker without modifying local training data."""
    archive = BytesIO()
    with ZipFile(path) as source, ZipFile(archive, 'w') as target:
        for entry in source.infolist():
            data = source.read(entry)
            # The reference NPZs were written with the Windows ZIP marker.
            entry.create_system = 0
            with target.open(entry, 'w', force_zip64=True) as member:
                member.write(data)
    return hashlib.sha256(archive.getbuffer()).hexdigest()


for name,h in ref['source'].items():
    if digest(raw/name)!=h: raise ValueError(f'Unexpected KuaiRec release: {name}')
from shutil import copyfile
copyfile(raw/'item_categories.csv','item_categories.csv')
packed=np.empty(12530806,dtype='i8')
i=0
for df in pd.read_csv(raw/'big_matrix.csv',usecols=['user_id','video_id','timestamp','watch_ratio'],chunksize=160000):
    assert np.isfinite(df.values).all()
    t=(df.timestamp.to_numpy()*1000).round().astype('i8')-1590000000000
    u=df.user_id.to_numpy(); v=df.video_id.to_numpy()
    assert 0<=t.min() and t.max()<2**34 and 0<=u.min() and u.max()<2**14 and 0<=v.min() and v.max()<2**14
    packed[i:i+len(t)]=(u<<49)+(v<<35)+(t<<1)+(df.watch_ratio.to_numpy()>=1)
    i+=len(t)
assert i==len(packed)
packed.sort()
assert not np.any((packed[1:]>>1==packed[:-1]>>1)&(packed[1:]!=packed[:-1]))
x=packed[np.r_[True,packed[1:]>>35!=packed[:-1]>>35]]
del packed
assert len(x)==ref['train_pairs']
# User, timestamp, video and binary response
x=(x&~((1<<49)-1))+(((x>>1)&((1<<34)-1))<<15)+(((x>>35)&16383)<<1)+(x&1)
x.sort()
u=(x>>49).astype('i2')
v=((x>>1)&16383).astype('i2')
time=((x>>15)&((1<<34)-1))+1590000000000
reward=(x&1).astype('i1')
del x
cut=np.partition(time,len(time)//4)[len(time)//4]
assert cut==1596278147457
# Preserve exact temporal ties and ordering within user without sending raw dates.
ordinal=np.cumsum(np.r_[True,(u[1:]!=u[:-1])|(time[1:]!=time[:-1])],dtype='i4')
np.savez_compressed('big.npz',u=u,v=v,delta=np.diff(ordinal,prepend=np.int32(0)).astype('u1'),history=time<cut,reward=reward)

# Replay the previous split RNG state. This 70th percentile only determines
# how many random numbers were consumed before splitting the Small users.
late=np.bincount(u[time>=np.quantile(time,.7)])
eligible=np.flatnonzero(late>=25)
rng=np.random.default_rng(20261208)
for user in np.sort(rng.choice(eligible,1500,replace=False)):
    rng.permutation(late[user])
sm=pd.read_csv(raw/'small_matrix.csv',usecols=['user_id','video_id','timestamp','watch_ratio'])
assert np.isfinite(sm.watch_ratio).all() and not sm.duplicated(['user_id','video_id']).any()
# Check the entire Small catalog against the deduplicated Big pairs.
seen=np.zeros((int(u.max())+1,16384),dtype=bool)
seen[u,v]=True
assert not seen[sm.user_id,sm.video_id].any()
users=np.sort(sm.user_id.unique()).astype('i4')
validation=rng.permutation(users)[:len(users)//2]
split=(~np.isin(users,validation)).astype('i1')
items=[]; labels=[]
sm.sort_values('timestamp',kind='stable',na_position='last',inplace=True)
for user,group in sm.groupby('user_id',sort=True):
    order=np.random.default_rng(90000+int(user)).permutation(len(group))[:1000]
    items.append(group.video_id.to_numpy()[order])
    labels.append(group.watch_ratio.to_numpy()[order]>=1)
assert len(users)==1411 and split.sum()==706
np.savez_compressed('small.npz',users=users,items=np.array(items,dtype='i4'),
                    reward=np.array(labels,dtype='i1'),split=split)
files={name:digest(name) for name in ref['files']}
for name, expected in ref['files'].items():
    if files[name] != expected:
        if not name.endswith('.npz') or frozen_npz_digest(name) != expected:
            raise ValueError(f'Prepared file differs from the frozen input: {name}')
        print(f'{name}: verified against the reference with the Windows ZIP marker')
out=dict(train_pairs=len(u),cutoff_ms=int(cut),source=ref['source'],files=files)
Path('sources.json').write_text(json.dumps(out,indent=2))
print(out)
