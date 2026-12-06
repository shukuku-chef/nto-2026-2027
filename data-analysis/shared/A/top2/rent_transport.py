from rent import folder,train,test,identity,fit,trial
import pandas as pd
import numpy as np
import json
def facets(past,target):
    ix=pd.MultiIndex.from_frame(target[identity]).to_flat_index()
    groups=past.groupby(identity).month
    counts=pd.Series(ix).map(groups.size())
    last=pd.Series(ix).map(groups.max())
    level=np.where(counts.isna(),'0',np.where(counts.eq(1),'1','2+'))
    gap=target.month.to_numpy()-last.to_numpy()
    lag=np.select([gap<=3,gap<=6,gap>6],['1-3','4-6','7+'],default='none')
    return pd.Series(level)+':'+pd.Series(lag)
if __name__=='__main__':
    target=facets(train,test).value_counts()
    out=[]
    for group,windows in [('main',[(6,6),(9,6),(12,6)]),('late',[(15,3)]),('stress',[(4,3),(7,3),(10,3),(13,3),(16,2)])]:
        for end,h in windows:
            tr=train[train.month<=end];va=train[train.month.between(end+1,end+h)]
            state=fit(tr,'ridge=25');seg=facets(tr,va).to_numpy()
            keys=pd.util.hash_pandas_object(va[identity],index=False).to_numpy()
            for name in ['A_4_v3','median','hetero median','repeat-only hetero median']:
                y=trial(tr,va,state,name)[0]
                out.append(pd.DataFrame(dict(window=group,end=end,facet=seg,name=name,err=abs(y/va.price.to_numpy()-1),key=keys)))
    d=pd.concat(out,ignore_index=True);g=d.groupby(['window','name','facet']).err.agg(['mean','size']).reset_index()
    g['target_n']=g.facet.map(target);g.to_csv(folder/'rent_facets.csv',index=False)
    score={}
    for (window,name),q in g.groupby(['window','name']):
        assert set(q.facet)==set(target.index)
        score.setdefault(window,{})[name]=np.average(q['mean'],weights=q.target_n)
    rng=np.random.default_rng(16);a=d.loc[d.window=='main'].pivot_table(index=['end','key','facet'],columns='name',values='err',aggfunc=['mean','size'])
    # Duplicate announcements within an origin and apartment are retained through size weights.
    gain=a['mean','A_4_v3']-a['mean','median']
    n=a['size','median'];f=a.index.get_level_values('facet')
    post_weight=(target/target.sum())/(n.groupby(f).sum()/n.sum())
    wt=post_weight.reindex(f).to_numpy()*n.to_numpy()
    paired=pd.DataFrame({'key':a.index.get_level_values('key'),'gain':gain.to_numpy()*wt,'w':wt}).groupby('key').sum()
    ix=rng.integers(len(paired),size=(3000,len(paired)))
    samples=paired.gain.to_numpy()[ix].sum(1)/paired.w.to_numpy()[ix].sum(1)
    result=dict(target=target.to_dict(),transported=score,CI_gain_main_median=np.quantile(samples,[.025,.975]).tolist(),stable_weights='fixed observed stratum weights; repeated apartment bootstrap')
    (folder/'rent_transport.json').write_text(json.dumps(result,indent=2))
    print(result)
