from pathlib import Path
import sys
import numpy as np
import pandas as pd
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'4'))
from cold_start import train,test,sample,fit,apply,identity
from cold_inference import design

def trial(tr,va,base,name):
    tr=tr.copy()
    tr['unit']=pd.MultiIndex.from_frame(tr[identity]).to_flat_index()
    tr['level']=np.log(tr.price)-tr.month*base['slope']
    g=tr.groupby('unit')
    n=g.size()
    deviations=tr.level-g['level'].transform('mean')
    obs_var=np.sum(deviations**2)/max(len(tr)-len(n),1)
    ids=pd.Series(pd.MultiIndex.from_frame(va[identity]).to_flat_index(),index=va.index)
    count=ids.map(n).fillna(0).to_numpy()
    if name=='A_4_v3':return apply(va,base),count
    remembered=ids.map(base['levels']).to_numpy()
    linear=base['model'].predict(design(va,base))+.75*np.log(va.area_m2/50).to_numpy()
    current=remembered.copy()
    if 'pooled' in name:
        cold=tr.drop_duplicates('unit')
        cold_mean=base['model'].predict(design(cold,base))+.75*np.log(cold.area_m2/50).to_numpy()
        between=np.var(cold.unit.map(base['levels'])-cold_mean)
        frac=obs_var/(obs_var+between*count)
        current=(1-frac)*current+frac*linear
    if 'median' in name:
        variances=np.full(len(va),obs_var)
        if 'hetero' in name:
            sq=(deviations**2).groupby(tr.unit).sum()
            variances=(ids.map(sq).fillna(0).to_numpy()+3*obs_var)/(np.maximum(count-1,0)+3)
        if 'repeat-only' in name:
            variances=np.where(count>=2,variances,0)
        current-=variances*(1+1/np.maximum(count,1))
    if 'last' in name:
        recent=tr.sort_values('month').groupby('unit').tail(1).set_index('unit')['level']
        current+=.12*(ids.map(recent).to_numpy()-remembered)
    if 'value' in name:
        avg=g.month.transform('mean')
        dt=tr.month-avg
        z=(g['level'].transform('mean')-np.log(33000))*dt
        gamma=np.dot(z,deviations)/(np.dot(z,z)+3000)
        current+=gamma*(remembered-np.log(33000))*(va.month.to_numpy()-ids.map(g.month.mean()).to_numpy())
    if 'cycle' in name:
        # Fit a strongly damped annual component after subtracting the within-unit mean.
        def features(d):
            phase=2*np.pi*d.month.to_numpy()/12
            return np.c_[np.sin(phase),np.cos(phase)]
        x=pd.DataFrame(features(tr),index=tr.index)
        means=x.groupby(tr.unit).mean()
        centered=x-x.groupby(tr.unit).transform('mean')
        coef=np.linalg.solve(centered.T@centered+np.eye(2)*550,centered.T@deviations)
        mu=np.column_stack([ids.map(means[j]).to_numpy() for j in [0,1]])
        current+=(features(va)-mu)@coef
    pred=apply(va,base)
    new=(np.exp(current+base['slope']*va.month.to_numpy())/500).round()*500
    if 'continuous' in name:
        new=np.exp(current+base['slope']*va.month.to_numpy())
    return np.where(count>0,new,pred),count
if __name__=='__main__':
    records=[]
    for group,windows in [('main',[(6,6),(9,6),(12,6)]),('late',[(15,3)]),('stress',[(4,3),(7,3),(10,3),(13,3),(16,2)]),('early',[(3,3)])]:
        for end,h in windows:
            tr=train[train.month<=end];va=train[train.month.between(end+1,end+h)]
            state=fit(tr,'ridge=25')
            for name in ['A_4_v3','median','continuous','continuous median','continuous hetero median','hetero median','repeat-only hetero median','pooled median','pooled median last','pooled median value','pooled median cycle']:
                pred,n=trial(tr,va,state,name)
                e=abs(pred/va.price-1)
                records.append(dict(window=group,end=end,h=h,name=name,mape=e.mean(),unseen=e[n==0].mean(),once=e[n==1].mean(),repeat=e[n>=2].mean(),near=e[va.month<=end+3].mean(),far=e[va.month>end+3].mean()))
    d=pd.DataFrame(records);d.to_csv(folder/'rent_folds.csv',index=False)
    print(d.groupby(['window','name']).mape.mean().round(7))
