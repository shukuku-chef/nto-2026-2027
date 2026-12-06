from sun import folder,train,run,forward,factors,alternative,GroupKFold,np,pd
from sklearn.linear_model import Ridge

def adjustments(tr,va,p,mode):
    y=tr.energy_kwh.to_numpy()
    a=forward(factors(tr),p,'censored')
    b=forward(factors(va),p,'censored')
    xs=factors(tr);vs=factors(va)
    weights=(np.maximum(a,0)/(.07+np.maximum(a,0)))**2
    residual=(y-a)/np.maximum(.05,a)
    residual=np.clip(residual,-.35,.35)
    result=[]
    for d,school in zip(vs[0],vs[-1]):
        gap=abs(d-xs[0]);gap=np.minimum(gap,365-gap)
        kernel=weights*np.exp(-.5*(gap/12)**2)
        if mode=='site':kernel*=school==xs[-1]
        result.append(np.dot(kernel,residual)/(sum(kernel)+20))
    return np.maximum(0,b*(1+np.array(result)))
if __name__=='__main__':
    out=[]
    for group,splits in [('main',GroupKFold(5).split(train,groups=train.date)),('quarter',GroupKFold(4).split(train,groups=pd.to_datetime(train.date).dt.quarter)),('month',GroupKFold(6).split(train,groups=pd.to_datetime(train.date).dt.month))]:
        for idx,(a,b) in enumerate(splits):
            tr,va=train.iloc[a],train.iloc[b];state=run(tr,va,'censored',True)
            ref=alternative(tr,va,'lat')
            for name in ['A_1_v3','censored','local','site']:
                pred=ref if name=='A_1_v3' else np.maximum(0,forward(factors(va),state,'censored')) if name=='censored' else adjustments(tr,va,state,name)
                out.append(dict(group=group,fold=idx,name=name,mae=abs(pred-va.energy_kwh).mean()))
    d=pd.DataFrame(out);d.to_csv(folder/'sun_smooth_folds.csv',index=False);print(d.groupby(['group','name']).mae.mean())
