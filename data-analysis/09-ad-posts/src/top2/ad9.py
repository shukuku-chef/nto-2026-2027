"""Cross-fitted classifiers for text regions, domains and channel-relative style."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,re,json,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'local_max'))
import ad_campaign as old
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from scipy.stats import rankdata
from v2 import markers,rank

URL=re.compile(r'(?:https?://|www\.)([^\s/?!#():]+)([^\s]*)',re.I)
CTA=re.compile(r'переход|пере[йд]|подробн|регистрац|запис|скача|забир|успе|присоедин|закаж|купит|подпис|участв|жми|получи|заполн|брон|доставк|звон|скидк|промокод')
def tokens(text):
    s=str(text).lower().replace('ё','е')
    return re.findall(r'[а-яa-z]+|\d+|[^\w\s]',s)
def engineering(text):
    s=str(text); low=s.lower().replace('ё','е'); url=list(URL.finditer(low))
    terms=tokens(s);parts=[]
    for name,z in [('body',terms),('head',terms[:38]),('tail',terms[-52:])]:
        stems=[t[:6] if t[0].isalpha() else ('NUM' if t[0].isdigit() else t) for t in z]
        parts += [name+'U'+t for t in stems]
        parts += [name+'B'+a+'|'+b for a,b in zip(stems,stems[1:])]
        if name!='body':
            for t in stems:
                if len(t)>=4:parts.extend(name+'C'+t[i:i+4] for i in range(len(t)-3))
    for link in url:
        host=link.group(1).strip('.').removeprefix('www.')
        parts+=['host'+host,'host_tail'+host if link.start()>.75*len(s) else 'host_body'+host]
        parts+=['urlpart'+x for x in re.findall('[a-zа-я]{2,}',link.group(2))[:6]]
    parts+=['mention'+t for t in re.findall(r'@(\w+)',low)]
    return parts
def numeric(df):
    extra=[]
    for s in df.text.fillna(''):
        s=str(s);low=s.lower();size=max(len(s),1);links=list(URL.finditer(low))
        place=[m.start()/size for m in links]
        p=[m.start()/size for m in CTA.finditer(low)]
        clauses=[len(c) for c in re.split(r'[.!?;]+',s) if c.strip()] or [0]
        words=re.findall(r'\w+',s)
        extra.append([len(links),len({m.group(1) for m in links}),min(place,default=-1),max(place,default=-1),
            len(p),min(p,default=-1),max(p,default=-1),len(clauses),np.mean(clauses),np.max(clauses),
            np.std(clauses),sum(t.isupper() for t in words),len(set(words))/max(1,len(words)),
            sum(ord(c)>65535 for c in s),s.count('@'),s.count('#'),s.count(':'),s.count('—'),
            sum(c.isdigit() for c in s)/size,np.log1p(size),np.log1p(len(words)),
            len(re.findall(r'\+?7[\s(\d-]{8,}|\d{2}[:.]\d{2}|\d+[ ]*(?:руб|₽|%)',low))])
    dates=pd.to_datetime(df.date)
    return np.column_stack([markers(df),np.log1p(df.views.to_numpy()),np.log1p(df.channel_subscribers.to_numpy()),
                            np.log((1+df.views)/(1+df.channel_subscribers)),np.sin(2*np.pi*dates.dt.hour/24),
                            np.cos(2*np.pi*dates.dt.hour/24),np.asarray(extra)])
def text_matrix(df):
    vec=HashingVectorizer(n_features=2**18,alternate_sign=False,norm=None,dtype=np.float32,
                          analyzer=engineering)
    x=vec.transform(df.text.fillna(''));x.data=1+np.log(x.data)
    return normalize(x).tocsr()
def reference(ch,num):
    mu=num.mean(0);sd=num.std(0)+.1
    stats={}
    for channel in np.unique(ch):
        z=num[ch==channel]
        stats[channel]=((z.sum(0)+10*mu)/(len(z)+10),len(z))
    return mu,sd,stats
def contextual(state,ch,num):
    mu,sd,stats=state
    averages=np.stack([stats.get(c,(mu,0))[0] for c in ch])
    return np.column_stack([num,np.clip((num-averages)/sd,-6,6)])
def fit_learners(x,z,ch,y):
    # Outer-fold test documents have no influence on IDF, NB weights or channel means.
    binary=x.sign();df=np.asarray(binary.sum(0)).ravel()
    idf=(1+np.log((len(y)+1)/(1+df))).astype(np.float32)
    count_pos=np.asarray(binary[y==1].sum(0)).ravel();count_neg=df-count_pos
    r=np.log((count_pos+1)/(count_neg+1))-np.log((sum(y)+1)/(len(y)-sum(y)+1))
    w=(.38+np.abs(r)*np.sqrt(df/(df+5))).astype(np.float32)
    xx=normalize(x.multiply(idf)).tocsr()
    svm=LinearSVC(C=.9,dual=True,random_state=884).fit(xx.multiply(w),y)
    lr=LogisticRegression(C=8,solver='liblinear',random_state=884,max_iter=400).fit(xx,y)
    ref=reference(ch,z)
    tree=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=12,min_samples_leaf=24,l2_regularization=7,
                                        random_state=884).fit(contextual(ref,ch,z),y)
    return idf,w,svm,lr,ref,tree
def margins(state,x,z,ch):
    idf,w,svm,lr,ref,tree=state
    xx=normalize(x.multiply(idf)).tocsr()
    return np.column_stack([svm.decision_function(xx.multiply(w)),lr.decision_function(xx),
                            tree.decision_function(contextual(ref,ch,z))])
def fit_extra(x,z,ch,y,groups):
    oof=np.zeros((len(y),3))
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=884).split(x,y,groups):
        model=fit_learners(x[tr],z[tr],ch[tr],y[tr])
        oof[va]=margins(model,x[va],z[va],ch[va])
    pool=LogisticRegression(C=.5,solver='liblinear',random_state=884).fit(oof,y)
    return fit_learners(x,z,ch,y),pool
def combine(extra,x,z,ch,previous):
    learners,pool=extra; inputs=margins(learners,x,z,ch)
    new=rank(pool.decision_function(inputs))
    return .66*previous+.34*new,new
def predict(model,frame):
    current=old.predict(model['old'],frame)[1]
    return combine(model['extra'],text_matrix(frame),numeric(frame),frame.channel.to_numpy(),current)[0]
def main():
    a=pd.read_csv(old.ROOT/'data/9/train.csv')
    folds=old.plans(a);del folds['thinned']
    times=pd.to_datetime(a.date);u=sorted(a.channel.unique())[2::4]
    folds['late_unseen']=[(np.flatnonzero(~a.channel.isin(u)&(times<'2024-06-01')),np.flatnonzero(a.channel.isin(u)&(times>='2024-06-01')))]
    x=text_matrix(a);z=numeric(a);ch=a.channel.to_numpy();y=a.is_ad.to_numpy();groups=old.norm(a).to_numpy()
    results={}
    for mode,splits in folds.items():
        rows=[]
        for i,(tr,va) in enumerate(splits):
            output=D/f'{mode}_{i}.npz'
            if output.exists():
                data=np.load(output);v2,previous,cand,standalone=[data[k] for k in ['v2','previous','cand','standalone']]
            else:
                oldstate=old.fit(a.iloc[tr],a.iloc[va])
                v2,previous=old.predict(oldstate,a.iloc[va]);del oldstate
                extra=fit_extra(x[tr],z[tr],ch[tr],y[tr],groups[tr])
                cand,standalone=combine(extra,x[va],z[va],ch[va],previous)
                np.savez_compressed(output,v2=v2,previous=previous,cand=cand,standalone=standalone,id=a.iloc[va].id,y=y[va])
            unseen=~np.isin(groups[va],groups[tr]);row={'n':len(va),'unique':int(unseen.sum())}
            for key,score in [('v2',v2),('campaign',previous),('new',cand),('extra',standalone)]:
                row[key]=roc_auc_score(y[va],score)
                row[key+'_unique']=roc_auc_score(y[va][unseen],score[unseen])
            rows.append(row);results[mode]=rows
            (D/'cv.json').write_text(json.dumps(results,indent=2));print(mode,i,row,flush=True)
    gain=lambda k:np.mean([r['new_unique']-r['campaign_unique'] for r in results[k]])
    accept=all(gain(k)>0 for k in ['original','channels','time','late_unseen']) and gain('original')>=.0005
    b=pd.read_csv(old.ROOT/'data/9/test.csv')
    if accept:
        model={'old':old.fit(a,b),'extra':fit_extra(x,z,ch,y,groups)}
        pred=predict(model,b);joblib.dump(model,D/'stack_model.joblib',compress=3)
        assert np.allclose(pred,predict(joblib.load(D/'stack_model.joblib'),b),atol=1.e-12)
    else:
        import shutil
        shutil.copyfile(D.parent/'local_max'/'9_model.joblib',D/'stack_model.joblib')
        pred=old.predict(joblib.load(D/'stack_model.joblib'),b)[1]
    pd.DataFrame({'id':b.id,'is_ad':pred}).to_csv(D/'stack.csv',index=False)
    (D/'selection.json').write_text(json.dumps({'model':'stack' if accept else 'campaign','weights':[.66,.34],
     'sha256':hashlib.sha256((D/'stack.csv').read_bytes()).hexdigest()},indent=2))
if __name__=='__main__': main()
