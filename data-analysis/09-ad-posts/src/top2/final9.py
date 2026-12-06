"""Audit all scenarios; select, save, and replay the final local model."""
import json,re,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from ad9 import old,D,text_matrix,numeric,fit_extra,combine
from channel_style import matrices,build,predict_style
from style_run import splits
from stress import stress_splits,thin
from time_prior import fit,offsets,adjust

def predict(state,q):
    # Rank-based components require all rows of the desired test batch.
    _,c=old.predict(state['old'],q)
    z=numeric(q)
    stack,_=combine(state['extra'],text_matrix(q),z,q.channel.to_numpy(),c)
    sty=predict_style(state['style'],matrices(q),z,q)
    return choices(stack,sty,state['prior'],q)[state['choice']]
def choices(stack,style,prior,q):
    known=q.channel.isin(prior['series']).to_numpy().astype(float)
    blend=(1-.33*known)*stack+.33*known*style
    sym,_=offsets(prior,q)
    prev,_=offsets(prior,q,past_only=True)
    purge7,_=offsets(prior,q,purge=7)
    purge14,_=offsets(prior,q,purge=14)
    prev14,_=offsets(prior,q,past_only=True,purge=14)
    return dict(no_time=blend,symmetric=adjust(blend,sym),past_only=adjust(blend,prev),
                conservative=adjust(blend,.65*prev+.35*sym,.20),
                component_purge7=adjust(blend,purge7),component_purge14=adjust(blend,purge14),
                component_past14=adjust(blend,prev14))
def similarity(train,q,cache):
    if cache.exists():return np.load(cache)['similarity']
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=145000,sublinear_tf=True,dtype=np.float32)
    docs=vec.fit_transform(train.text.map(old.canonical))
    qry=vec.transform(q.text.map(old.canonical))
    values=np.concatenate([(qry[i:i+80]@docs.T).max(axis=1).toarray().ravel() for i in range(0,len(q),80)])
    np.savez_compressed(cache,similarity=values)
    return values
def evaluate():
    a=pd.read_csv(old.ROOT/'data/9/train.csv');folds=splits(a)
    for k,s in stress_splits(a).items():folds[k]=[s]
    out={}
    for mode,samples in folds.items():
        rows=[]
        for i,(tr,va) in enumerate(samples):
            first=D/f'{mode}_{i}.npz';second=D/f'style_{mode}_{i}.npz'
            if first.exists() and second.exists():
                b=np.load(first);sty=np.load(second)['pred']
            elif (D/f'stress_{mode}.npz').exists():
                b=np.load(D/f'stress_{mode}.npz');sty=b['style']
            else:continue
            at=a.iloc[tr];q=a.iloc[va]
            if mode=='thinned':at=thin(at)
            assert np.array_equal(b['id'],q.id)
            y=q.is_ad.to_numpy();prior=fit(at);p=choices(b['cand'],sty,prior,q)
            p.update(v2=b['v2'],campaign=b['previous'],stack=b['cand'],unconditional_style=.67*b['cand']+.33*sty)
            new_text=~old.norm(q).isin(old.norm(at)).to_numpy()
            sim=similarity(at,q,D/f'dup_{mode}_{i}.npz')
            # Excluding exact normalized duplicates as well as very similar campaign copies.
            campaigns=new_text&(sim<.80)
            rows.append({'all':{k:roc_auc_score(y,v) for k,v in p.items()},
                         'text':{k:roc_auc_score(y[new_text],v[new_text]) for k,v in p.items()},
                         'campaign':{k:roc_auc_score(y[campaigns],v[campaigns]) for k,v in p.items()},
                         'counts':[len(q),int(new_text.sum()),int(campaigns.sum())]})
            frame=pd.DataFrame({'id':q.id,'label':y,'channel':q.channel,'date':q.date,'unique_text':new_text,'unique_campaign':campaigns})
            for k,v in p.items():frame[k]=v
            frame.to_csv(D/f'oof_{mode}_{i}.csv',index=False)
        if rows:out[mode]=rows
    (D/'final_cv.json').write_text(json.dumps(out,indent=2))
    return out
def average(out,k,n,mask):
    return np.mean([r[mask][n] for r in out[k]])
def select(out):
    def gain(k,n,mask='text'):
        return average(out,k,n,mask)-average(out,k,'no_time',mask)
    stable=all(average(out,k,'no_time','text')>average(out,k,'campaign','text') for k in ['original','channels','time','late_unseen','random_fresh'])
    if not stable:return 'fallback'
    eligible=[]
    for n in ['symmetric','past_only','conservative']:
        a=[gain(k,n) for k in ['original','random_fresh','thinned','time']]
        b=[gain(k,n,m) for k in ['symmetric_gap14','past_only_gap14','random_fresh','thinned'] for m in ['text','campaign']]
        if min(a)>=0 and sum(x>0 for x in a)>=3 and min(b)>=-.0015:eligible.append(n)
    return max(eligible,key=lambda n:gain('original',n)) if eligible else 'no_time'
def fit_final(choice):
    a=pd.read_csv(old.ROOT/'data/9/train.csv');b=pd.read_csv(old.ROOT/'data/9/test.csv')
    z=numeric(a);mats=matrices(a)
    state=dict(choice=choice,old=old.fit(a,b),
               extra=fit_extra(text_matrix(a),z,a.channel.to_numpy(),a.is_ad.to_numpy(),old.norm(a).to_numpy()),
               style=build(a,mats,z),prior=fit(a))
    p=predict(state,b)
    joblib.dump(state,D/'9_final.joblib',compress=3)
    del state
    replay=predict(joblib.load(D/'9_final.joblib'),b)
    assert np.allclose(p,replay,rtol=0,atol=1.e-12)
    out=b[['id']].copy();out['is_ad']=p
    sample=pd.read_csv(old.ROOT/'data/9/sample_submission.csv')
    assert out.columns.equals(sample.columns) and out.id.equals(sample.id) and out.id.is_unique and np.isfinite(p).all()
    out.to_csv(D/'9_final.csv',index=False)
    return {'choice':choice,'rows':len(out),'max_abs_diff':float(np.max(abs(p-replay))),
            'sha256':hashlib.sha256((D/'9_final.csv').read_bytes()).hexdigest()}
if __name__=='__main__':
    import sys
    out=evaluate()
    if '--fit' in sys.argv:
        assert len(out)==10
        choice=select(out)
        assert choice!='fallback','Full model lost one required regime; inspect eligible earlier candidate.'
        print(choice,flush=True)
        detail=fit_final(choice)
        (D/'final_selection.json').write_text(json.dumps(detail,indent=2))
