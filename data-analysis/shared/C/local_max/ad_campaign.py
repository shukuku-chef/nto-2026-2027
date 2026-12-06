"""Locally weighted nearest-campaign correction to the v2 ad rank."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,re,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'9'))
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from pu import ROOT,plans
from v2 import models
from snapshot import predict as base_predict
from scipy.special import expit
def canonical(s):
    s=str(s).lower().replace('ё','е')
    s=re.sub(r'https?://\S+|@\w+',' ссылка ',s)
    s=re.sub(r'\b(?:erid|инн|огрн)\s*[:=]?\s*\w+', ' ',s)
    return ' '.join(t[:6] for t in re.findall(r'[а-яa-z]+|%',s))[:3200]
def norm(df):
    return df.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
def fit(a,b):
    v2=models(a,b,return_state=True)
    vector=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=145000,sublinear_tf=True,dtype=np.float32)
    corpus=vector.fit_transform(a.text.map(canonical))
    return dict(base=v2,vectorizer=vector,index=corpus,y=a.is_ad.to_numpy(dtype='float32'))
def predict(state,b):
    baseline=base_predict(state['base'],b)
    query=state['vectorizer'].transform(b.text.map(canonical))
    y=state['y'];result=[]
    for start in range(0,len(b),96):
        sim=(query[start:start+96]@state['index'].T).toarray()
        ix=np.argpartition(sim,-10,axis=1)[:,-10:]
        ksim=np.take_along_axis(sim,ix,axis=1)
        w=np.exp(12*(ksim-ksim.max(1,keepdims=True)))
        prob=(w*y[ix]).sum(1)/w.sum(1)
        confidence=np.clip((ksim.max(1)-.18)/.77,0,1)**1.5
        row=baseline[start:start+len(sim)]
        result.append((1-.70*confidence)*row+.70*confidence*(.04+.95*prob))
    return baseline,np.concatenate(result)
def main():
    a=pd.read_csv(ROOT/'data/9/train.csv')
    folds=plans(a);del folds['thinned']
    # Unseen-channel, late-period test. The channel list depends only on channel IDs.
    d=pd.to_datetime(a.date)
    chosen=sorted(a.channel.unique())[2::4]
    folds['late_unseen']=[(np.flatnonzero((~a.channel.isin(chosen))&(d<'2024-06-01')),
                           np.flatnonzero(a.channel.isin(chosen)&(d>='2024-06-01')))]
    out={}
    for mode,splits in folds.items():
        rows=[]
        for tr,va in splits:
            at,b=a.iloc[tr],a.iloc[va]
            state=fit(at,b);old,new=predict(state,b)
            unseen=~norm(b).isin(norm(at))
            rows.append(dict(n=len(b),n_unique=int(unseen.sum()),baseline=roc_auc_score(b.is_ad,old),
                 candidate=roc_auc_score(b.is_ad,new),base_unique=roc_auc_score(b.is_ad[unseen],old[unseen]),
                 new_unique=roc_auc_score(b.is_ad[unseen],new[unseen])))
            print(mode,rows[-1],flush=True);del state
        out[mode]=rows
        (D/'9_validation.json').write_text(json.dumps(out,indent=2))
    def gain(mode,key,base):
        return np.mean([r[key]-r[base] for r in out[mode]])
    viable=all(gain(mode,'new_unique','base_unique')>0 for mode in ('original','channels','time','late_unseen'))
    viable &= gain('original','new_unique','base_unique')>=.001 and min(gain(m,'new_unique','base_unique') for m in ['stress_low','stress_high'])>=-.0005
    if viable:
        b=pd.read_csv(ROOT/'data/9/test.csv'); state=fit(a,b)
        joblib.dump(state,D/'9_model.joblib',compress=3)
        scores=predict(state,b)[1]; replay=predict(joblib.load(D/'9_model.joblib'),b)[1]
        assert np.allclose(scores,replay,rtol=0,atol=1.e-12)
        pd.DataFrame({'id':b.id,'is_ad':scores}).to_csv(D/'9.csv',index=False)
if __name__=='__main__':main()
