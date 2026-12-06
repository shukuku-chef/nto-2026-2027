"""Fresh folds for prospective prediction, purging and deliberately thinned ad marking."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.model_selection import GroupShuffleSplit
from ad9 import old,numeric,text_matrix,fit_extra,combine,D
from channel_style import matrices,build,predict_style
def stress_splits(a):
    dates=pd.to_datetime(a.date)
    val=(dates>='2024-04-01')&(dates<'2024-05-15')
    past=(dates<'2024-03-18')
    far=past|(dates>='2024-05-29')
    rand=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=91273).split(a,groups=old.norm(a)))
    return {'random_fresh':rand,
        'past_only_gap14':(np.flatnonzero(past),np.flatnonzero(val)),
        'symmetric_gap14':(np.flatnonzero(far),np.flatnonzero(val)),
        'thinned':old.plans(a)['original'][0]}
def thin(frame):
    out=frame.copy();rng=np.random.default_rng(7571);which=out.channel.isin(sorted(out.channel.unique())[::2])
    drop=which&(out.is_ad==1)&(rng.random(len(out))<.60)
    out.loc[drop,'is_ad']=0
    return out
def main():
    a=pd.read_csv(old.ROOT/'data/9/train.csv')
    raw=matrices(a);x=text_matrix(a);z=numeric(a);ch=a.channel.to_numpy()
    groups=old.norm(a).to_numpy()
    for name,(tr,va) in stress_splits(a).items():
        file=D/f'stress_{name}.npz'
        if file.exists():continue
        train=a.iloc[tr].copy();q=a.iloc[va]
        if name=='thinned':train=thin(train)
        old_model=old.fit(train,q);v2,previous=old.predict(old_model,q);del old_model
        extra=fit_extra(x[tr],z[tr],ch[tr],train.is_ad.to_numpy(),groups[tr])
        base,alone=combine(extra,x[va],z[va],ch[va],previous);del extra
        style_model=build(train,[m[tr] for m in raw],z[tr])
        style=predict_style(style_model,[m[va] for m in raw],z[va],q);del style_model
        np.savez_compressed(file,v2=v2,previous=previous,cand=base,standalone=alone,style=style,id=q.id,y=q.is_ad)
        print(name,len(train),len(q),flush=True)
if __name__=='__main__':main()
