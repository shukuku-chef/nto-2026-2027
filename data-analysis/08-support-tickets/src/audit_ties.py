"""Cross-fit tie-breaking strategies on all labelled rows."""
import hashlib
import json
from pathlib import Path
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from solve import np,pd,here,data,invert
train,test=[pd.read_csv(data/f'{s}.csv') for s in ('train','test')]

def scores(frame,name):
    key=hashlib.sha256()
    for f in [data/f'{name}.csv',data/'issues.csv',data/'model/head.pt',data/'model/score.py',*(sorted((here/'encoder').iterdir()))]:
        key.update(hashlib.file_digest(f.open('rb'),'sha256').digest())
    f=here/f'cache_{name}_{key.hexdigest()[:16]}.npy'
    if f.exists():
        a=np.load(f,allow_pickle=False)
        assert a.shape==(len(frame),10)
        return a
    a=invert(frame)
    with f.with_suffix('.tmp').open('wb') as out:
        np.save(out,a)
    f.with_suffix('.tmp').replace(f)
    return a

def priors(support,rows,keys,pseudo):
    def groups(d):
        return d[keys].astype(str).agg('|'.join,axis=1)
    counts=pd.crosstab(groups(support),support.issue_code).reindex(columns=range(10),fill_value=0)
    counts=counts.reindex(groups(rows)).fillna(0).to_numpy()
    return (counts+pseudo)/(counts.sum(1)[:,None]+10*pseudo)

def candidates(frame,score):
    err=np.abs(score-frame.score.to_numpy()[:,None])
    return err,err<=.0005005

def methods(support,rows,err):
    single={k:priors(support,rows,[k],5) for k in ['product','plan','city','channel','age_bin','ticket_bin']}
    cat=list(single)[:4]
    X=pd.get_dummies(support[cat+['tenure_months','prev_tickets']],dtype=float)
    Z=pd.get_dummies(rows[cat+['tenure_months','prev_tickets']],dtype=float).reindex(columns=X.columns,fill_value=0)
    scaler=StandardScaler().fit(X)
    model=LogisticRegression(C=.01,max_iter=600).fit(scaler.transform(X),support.issue_code)
    global_freq=np.bincount(support.issue_code,minlength=10)+1
    return dict(product=single['product'],closest=-err,global_frequency=np.broadcast_to(global_freq,err.shape),
                plan=single['plan'],channel=single['channel'],city=single['city'],
                product_plan=priors(support,rows,['product','plan'],5),
                product_channel=priors(support,rows,['product','channel'],5),
                combined_priors=sum(np.log(v) for v in single.values()),
                regularized_logistic=model.predict_proba(scaler.transform(Z)))

def main():
    frame=train.assign(age_bin=train.tenure_months//24,ticket_bin=train.prev_tickets.clip(upper=3))
    tr_score=scores(train,'train')
    test_score=scores(test,'test')
    err,mask=candidates(frame,tr_score)
    y=train.issue_code.to_numpy()
    truth_mask=mask[np.arange(len(train)),y]
    assert truth_mask.all()
    ambiguous=mask.sum(1)>1
    pred={}
    fold_accuracy={}
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=1926).split(frame,y):
        for method,weights in methods(frame.iloc[tr],frame.iloc[va],err[va]).items():
            p=np.argmax(np.where(mask[va],weights,-np.inf),axis=1)
            pred.setdefault(method,np.empty(len(frame),int))[va]=p
            fold_accuracy.setdefault(method,[]).append(float(np.mean(p==y[va])))
    rows={}
    base=pred['product']==y
    for method,p in pred.items():
        ok=p==y
        win=int((ok & ~base).sum())
        lose=int((~ok & base).sum())
        rows[method]=dict(total_correct=int(ok.sum()),ambiguous_correct=int(ok[ambiguous].sum()),
                          accuracy=float(ok.mean()),fold_accuracy=fold_accuracy[method],
                          wins_vs_product=win,losses_vs_product=lose,
                          paired_p=binomtest(win,win+lose).pvalue if win+lose else 1.)
    _,test_mask=candidates(test,test_score)
    result=dict(n=len(frame),ambiguous=int(ambiguous.sum()),test_ambiguous=int((test_mask.sum(1)>1).sum()),methods=rows)
    (here/'tie_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__':
    main()
