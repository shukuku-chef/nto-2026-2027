from pathlib import Path
import numpy as np
import pandas as pd
def summarize(d):
    # Cluster bootstrap on date (solar task) or exact apartment (rental task).
    g=d.groupby('key').agg(gain=('gain','sum'),n=('gain','size'))
    rng=np.random.default_rng(591)
    sample=rng.integers(len(g),size=(3000,len(g)))
    means=g.gain.to_numpy()[sample].sum(1)/g.n.to_numpy()[sample].sum(1)
    return dict(paired_mean=d.gain.mean(),q025=np.quantile(means,.025),q975=np.quantile(means,.975),clusters=len(g))
if __name__=='__main__':
    import sys,json
    task=sys.argv[1]
    result={}
    out=[]
    if task=='1':
        from sun import train,alternative,run,GroupKFold,estimate
        for a,b in GroupKFold(5).split(train,groups=train.date):
            tr,va=train.iloc[a],train.iloc[b];ref=alternative(tr,va,'lat')
            model=run(tr,va,'censored air');prev=estimate(tr,va,'sun')
            for name,old in [('A_1_v3',ref),('submitted',prev)]:
                out.append(pd.DataFrame(dict(key=va.date,name=name,gain=abs(old-va.energy_kwh)-abs(model-va.energy_kwh))))
    else:
        from rent import train,fit,trial,identity
        for c in [6,9,12]:
            tr=train[train.month<=c];va=train[train.month.between(c+1,c+6)];state=fit(tr,'ridge=25')
            ref=trial(tr,va,state,'A_4_v3')[0]
            key=pd.util.hash_pandas_object(va[identity],index=False)
            for name in ['median','pooled median cycle']:
                mod=trial(tr,va,state,name)[0]
                out.append(pd.DataFrame(dict(key=key,name=name,gain=abs(ref/va.price-1)-abs(mod/va.price-1))))
    for n,g in pd.concat(out).groupby('name'):result[n]=summarize(g)
    Path(__file__).with_name(f'paired_{task}.json').write_text(json.dumps(result,indent=2))
    print(result)
