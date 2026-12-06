"""Cross-fitted conditional quantile transport to the cold reference population."""
from invariant import *
from scipy.special import ndtr
def bio(c,mean,sd):
    z=(c-mean)/sd;w=z[:,:7].clip(-4,4);j,k=np.tril_indices(7)
    return np.column_stack([z,.35*w[:,j]*w[:,k]])
def reference(train):
    train=train[train.temperature<=6]
    c=controls(train);mean=c.mean(0);sd=np.maximum(c.std(0),.5)
    x=bio(c,mean,sd);gas=np.log(train.ethylene.to_numpy())
    cross=np.zeros(len(train));ms=[]
    for tr,va in KFold(4,shuffle=True,random_state=293).split(x):
        m=Ridge(alpha=15).fit(x[tr],gas[tr]);cross[va]=m.predict(x[va]);ms.append(m)
    return train,mean,sd,ms,gas-cross
def keys(df):
    return np.column_stack([df.storage_days/20.,df.firmness/1.35,df.brix/2.5])
def weight(train,held,temperature):
    src=keys(train);val=keys(held)
    dist=np.sum((val[:,None,:]-src[None,:,:])**2,axis=2)
    if temperature:dist+=((held.temperature.to_numpy()[:,None]-train.temperature.to_numpy())/4.)**2
    sim=np.exp(-.5*np.minimum(30,dist))
    sim*=np.where(held.variety.to_numpy()[:,None]==train.variety.to_numpy(),1.,.15)
    sim+=.008 # pool sparse conditional tails
    return sim
def payload(ref,target,slope):
    train,mean,sd,ms,rs=ref
    xx=bio(controls(target),mean,sd)
    expected=np.mean([m.predict(xx) for m in ms],axis=0)
    old=np.log(target.ethylene.to_numpy())-slope*(target.temperature.to_numpy()-4)
    r=old-expected
    result=np.empty(len(target))
    sort=np.argsort(rs);sorted_r=rs[sort]
    for tr,va in KFold(4,shuffle=True,random_state=811).split(target):
        vals=target.iloc[va]
        kt=weight(target.iloc[tr],vals,True)
        qs=(kt*(r[tr][None,:]<=r[va,None])).sum(1)/kt.sum(1)
        ks=weight(train,vals,False)[:,sort];cdf=(np.cumsum(ks,axis=1)-.5*ks)/ks.sum(1)[:,None]
        for i,v in enumerate(va):
            result[v]=expected[v]+np.interp(qs[i].clip(.008,.992),cdf[i],sorted_r)
    return old,result
def estimate_slope(df,phys):
    # Within-variety/10-day age-cell centered partial dependence; a robust sandwich SE by row.
    control=pd.get_dummies(df.variety.astype(str)+'_'+(df.storage_days//10).astype(str),dtype=float).to_numpy()
    if phys:
        raw=controls(df)[:,:7]
        z=(raw-raw.mean(0))/np.maximum(raw.std(0),.1);i,j=np.tril_indices(7)
        control=np.column_stack([control,z,.35*z[:,i]*z[:,j]])
    t=df.temperature.to_numpy();lg=np.log(df.ethylene.to_numpy())
    t=t-control@np.linalg.lstsq(control,t,rcond=1e-8)[0]
    lg=lg-control@np.linalg.lstsq(control,lg,rcond=1e-8)[0]
    slope=np.dot(t,lg)/np.dot(t,t);err=lg-slope*t
    se=np.sqrt(np.sum((t*err)**2))/np.dot(t,t)
    return dict(n=len(t),slope=slope,ci95=[slope-1.96*se,slope+1.96*se])
def run():
    eligible=a.storage_days>=10;cold=(a.temperature<=6)&eligible;norm={}
    for name,data in [('cold_lab',a[cold]),('warm_lab',a[(a.temperature>7)&eligible]),('line',b)]:
        norm[name]=dict(age_variety=estimate_slope(data,False),plus_physiology=estimate_slope(data,True))
    regimes=['constant','conditional','compression','age_variety_shift','latent_quality_shift','mixed_stores']
    out={}
    for tag,folds in [('by_day',GroupKFold(5).split(a,y,a.storage_days)),
                      ('fresh',StratifiedKFold(5,shuffle=True,random_state=16411).split(a,y))]:
        predictions={k:np.full((len(y),3),np.nan) for k in regimes}
        for fold,(tr,va) in enumerate(folds):
            state={};x,_,_,_=refine.design(tr,state)
            model=LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr])
            ref=reference(a.iloc[tr])
            for mode in regimes:
                ids=va[eligible.to_numpy()[va] if mode=='mixed_stores' else cold.to_numpy()[va]]
                work=a.iloc[ids].copy();rng=np.random.default_rng(202612+fold)
                if mode=='age_variety_shift':
                    prob=.25+.42*(work.storage_days>45).astype(float)+.25*work.variety.eq('Гала').astype(float)
                    keep=rng.random(len(work))<prob;ids=ids[keep];work=work[keep].copy()
                if mode=='latent_quality_shift':
                    _,cent,scale,ms,_=ref
                    pred=np.mean([m.predict(bio(controls(work),cent,scale)) for m in ms],axis=0)
                    off=np.log(work.ethylene.to_numpy())-pred
                    keep=rng.random(len(work))<(.2+.75*ndtr(off/.23));ids=ids[keep];work=work[keep].copy()
                t0=work.temperature.to_numpy();t1=rng.choice(b.temperature,len(work))
                m=np.clip((6.8-work.firmness.to_numpy())/1.3,-2,2)
                effect=(.018+.016*m)*(t1-t0) if mode in ['conditional','mixed_stores'] else .018*(t1-t0)
                gas=np.log(work.ethylene.to_numpy())
                if mode=='compression':gas=gas*.85+.25
                work['ethylene']=np.exp(gas+effect);work['temperature']=t1
                old,new=payload(ref,work,state['slope'])
                for j,q in enumerate([old,.5*(old+new),new]):
                    predictions[mode][ids,j]=model.decision_function(neutral(work,state,q))
        out[tag]={}
        for name,p in predictions.items():
            use=np.isfinite(p[:,0]);out[tag][name]={k:evaluate(y[use],p[use,0],p[use,j],weights(use)) for k,j in [('half',1),('full',2)]}
        print(tag,{k:round(v['half']['delta'],5) for k,v in out[tag].items()},flush=True)
    ref=reference(a);state={};refine.design(np.arange(len(y)),state)
    old,new=payload(ref,b,state['slope'])
    out['line_effect']={'median_abs_change_log_gas':float(np.median(abs(new-old))),'p90_abs_change_log_gas':float(np.quantile(abs(new-old),.9)),'mean_change_log_gas':float(np.mean(new-old))}
    out['partial_slope']=norm
    (d/'quantile.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
