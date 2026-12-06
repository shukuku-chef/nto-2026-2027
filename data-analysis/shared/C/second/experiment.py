from pathlib import Path
import os,sys,json,time,hashlib
D=Path(__file__).resolve().parent
os.environ.update(TMPDIR=str(D/'tmp'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
sys.dont_write_bytecode=True
from structural import *
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
import joblib
def scenario_masks(frame):
    s=signals(frame);c=frame.channel.to_numpy()
    r=np.random.default_rng(81462); channels=np.array(sorted(set(c)))
    selected=set(r.choice(channels,size=round(.67*len(channels)),replace=False))
    native=(s[:,0]==0)&(s[:,5]==0)&((s[:,4]>0)|(s[:,1]>0)|(s[:,2]>0)|(s[:,9]>0))
    direct=(np.array([k in selected for k in c]))&((s[:,0]>0)|(s[:,3]>0)|(s[:,5]>0)|(s[:,6]>0))
    return {'native':(native,r.random(len(c))<np.where(native,.85,.15)),
            'direct':(direct,r.random(len(c))<np.where(direct,.80,.10)),
            'natural':(np.ones(len(c),bool),np.zeros(len(c),bool))}
def folds(a):
    grouping=old.norm(a).to_numpy()
    random=next(GroupShuffleSplit(n_splits=1,test_size=.28,random_state=14517).split(a,groups=grouping))
    date=pd.to_datetime(a.date)
    return {'random':random,'future':(np.flatnonzero(date<'2024-05-01'),np.flatnonzero(date>='2024-05-01'))}
def train_case(a,tr,va,kind,split,masks):
    t=a.iloc[tr].copy();q=a.iloc[va].copy()
    risk,hide=masks[kind];original=t.is_ad.to_numpy().copy()
    t.loc[t.index[hide[tr]],'is_ad']=0
    start=time.monotonic()
    exact=fit_v3(t,q,dict(calendar='conservative',language=False,signatures=True,name='signature'))
    base=predict_v3(exact,q);del exact
    pu=fit_pu(t);semantic,propensity=score_pu(pu,q)
    candidate=combine(base,semantic,propensity)
    unique=~old.norm(q).isin(old.norm(t))
    # No content from test.csv is used to design, train or measure this study.
    result=pd.DataFrame({'id':q.id,'channel':q.channel,'date':q.date,'truth':q.is_ad,
                         'type_at_risk':risk[va],'masked_positive':hide[va]&(q.is_ad==1),
                         'unique':unique,'v3':base,'candidate':candidate,'semantic':semantic,'propensity':propensity})
    result.to_csv(D/f'{split}_{kind}.csv',index=False)
    if kind=='natural':matched=np.ones(len(q),bool)
    else:matched=risk[va]&((q.is_ad.to_numpy()==0)|hide[va])
    out=dict(split=split,scenario=kind,n_train=len(t),n_validation=len(q),train_positive_before=int(original.sum()),
             train_positive_after=int(t.is_ad.sum()),true_hidden_positive_eval=int(result.masked_positive.sum()),
             matched_eval=int(matched.sum()),mean_estimated_propensity=float(np.mean(propensity)),seconds=time.monotonic()-start)
    for n,m in [('full',np.ones(len(q),bool)),('unique',unique.to_numpy()),('matched_hidden',matched)]:
        out[n]={k:roc_auc_score(result.truth[m],result[k][m]) for k in ['v3','candidate','semantic']}
    (D/f'{split}_{kind}.json').write_text(json.dumps(out,indent=2))
    print(split,kind,out,flush=True)
def main():
    a=pd.read_csv(old.ROOT/'data/9/train.csv'); split=sys.argv[1]
    tr,va=folds(a)[split];m=scenario_masks(a)
    for kind in ['native','direct','natural']:
        if not (D/f'{split}_{kind}.json').exists():train_case(a,tr,va,kind,split,m)
if __name__=='__main__':main()
