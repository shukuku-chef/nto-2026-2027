from pathlib import Path
import re, sys, json
from datetime import date
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.sparse import csr_matrix
from scipy.special import expit
root=Path(__file__).resolve().parent
data=root/'data'
sys.path.insert(0,str(data))
import score
tr,te,sample=[pd.read_csv(data/f'{k}.csv',dtype=str,keep_default_na=False) for k in ('train','test','sample_submission')]
cor=pd.read_parquet(data/'corpus.parquet')
dates=cor.date.astype(str).to_numpy()
ids=cor.post_id.to_numpy()
texts=cor.text.fillna('').to_numpy()
qs=pd.concat([tr,te],ignore_index=True)
def words(x):
    return [t[:5] for t in re.findall(r'[а-яёa-z0-9]+',x.lower().replace('ё','е')) if len(t)>1]
vec=CountVectorizer(analyzer=words,min_df=2,dtype=np.float32)
mat=vec.fit_transform(texts)
idf=np.log1p((len(cor)-mat.getnnz(axis=0)+.5)/(mat.getnnz(axis=0)+.5)).astype('f')
dl=np.asarray(mat.sum(axis=1)).ravel()
mean=dl.mean()
rep=np.repeat(1.2*(.4+.6*dl/mean),np.diff(mat.indptr))
mat.data[:]=mat.data*2.2/(mat.data+rep)*idf[mat.indices]
qm=vec.transform(qs.question)
qm.data[:]=1
vectors=np.load(root/'e5-vectors.npy',mmap_mode='r')
assert vectors.shape==(len(qs)+len(cor),384) and np.all(np.linalg.norm(vectors,axis=1)>.99)
query_vecs=vectors[:len(qs)]
passages=vectors[len(qs):]
raw=[]; idx=[]; target=[]
for i,r in enumerate(qs.itertuples()):
    s=(mat@qm[i].T).toarray().ravel()
    dense=passages@query_vecs[i]
    eligible=dates<=r.asked_at
    dense[~eligible]=-2
    s[~eligible]=-1
    def top(values,k):
        idx=np.argpartition(-values,k-1)[:k]
        return idx[np.argsort(-values[idx],kind='stable')]
    lex_top=top(s,100)
    emb_top=top(dense,100)
    cand=np.union1d(lex_top,emb_top)
    a={v:k+1 for k,v in enumerate(lex_top)}
    b={v:k+1 for k,v in enumerate(emb_top)}
    fusion=np.array([1/(20+a.get(j,1000))+1/(20+b.get(j,1000)) for j in cand])
    ix=cand[top(fusion,45)]
    gold=set(str(r.evidence).split())
    q=set(words(r.question))
    feats=[]
    for rank,j in enumerate(ix):
        t=set(words(texts[j])); hit=q&t
        sen=max((len(q.intersection(words(v))) for v in re.split(r'[.!?\n]',texts[j])),default=0)
        age=(pd.Timestamp(r.asked_at)-pd.Timestamp(dates[j])).days
        proper=set(words(' '.join(re.findall(r'\b[А-ЯЁ][а-яё]{2,}',r.question))))
        num=set(re.findall(r'\d+',r.question))
        postnums=set(re.findall(r'\d+',texts[j]))
        rarewords=sorted(q,key=lambda w:idf[vec.vocabulary_[w]] if w in vec.vocabulary_ else 0,reverse=True)
        title=set(words(texts[j][:150]))
        sentiments=['отмен','перен','план','прош','состоя','откры','обещ','ремонт','нача','заверш','будет','прове','смог','срок']
        flags=[int(tk in texts[j].lower()) for tk in sentiments]
        feats.append([s[j],s[j]/max(1,s[ix[0]]),rank,len(hit)/max(1,len(q)),sen/max(1,len(q)),age,len(t),len(q),
                      dense[j],dense[j]-dense[emb_top[0]],a.get(j,101),b.get(j,101),len(proper&t),len(proper-t),len(title&q),len(num&postnums),sum(w in t for w in rarewords[:3]),
                      dates[j].startswith(r.asked_at[:4]),sum(len(w) for w in hit),*flags])
    raw.append(feats);idx.append(ix);target.append([str(ids[j]) in gold for j in ix])
raw=np.asarray(raw);idx=np.asarray(idx);target=np.asarray(target)
month='январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр'.split()
def guess(r,ix):
    f=r.answer_format
    t=texts[ix[0]].lower()
    if f=='yesno':return 'no'
    if f=='status':return 'promised'
    if f=='choice':
        opts=json.loads(r.options)
        return 'abcd'[np.argmax([len(set(words(o[2:]))&set(words(t))) for o in opts])]
    if f=='number':
        numbers=list(re.finditer(r'(?<!\d)\d+(?:[.,]\d+)?',t))
        if not numbers:return 'no_info'
        unit=words(r.unit)
        best=max(numbers,key=lambda m:sum(u in t[m.end():m.end()+22] for u in unit)-.3*(1900<float(m[0].replace(',','.'))<2100))
        return best[0].replace(',','.')
    for day,m in re.findall(r'\b(\d{1,2})\s+([а-я]+)',t):
        for k,stem in enumerate(month,1):
            if m.startswith(stem) and 1<=int(day)<=28:return f'{dates[ix[0]][:4]}-{k:02}-{int(day):02}'
    return dates[ix[0]]
ranking=np.zeros_like(idx,dtype=np.float32)
def run(train,valid,learn):
    ranker=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=9,l2_regularization=10,random_state=42)
    ranked=idx.copy()
    if learn:
        ranker.fit(raw[train].reshape(-1,raw.shape[-1]),target[train].ravel())
        pr=ranker.predict_proba(raw[valid].reshape(-1,raw.shape[-1]))[:,1].reshape(-1,idx.shape[1])
        ranking[valid]=pr
        ranked[valid]=np.take_along_axis(idx[valid],np.argsort(-pr,axis=1),axis=1)
    outputs=[]
    for i in valid:
        r=qs.iloc[i]; ix=ranked[i]
        outputs.append([r.qid,guess(r,ix),' '.join(map(str,ids[ix[:5]]))])
    out=pd.DataFrame(outputs,columns=sample.columns)
    if learn:
        for fmt in ['yesno','status']:
            a=train[qs.answer_format.iloc[train].values==fmt]
            b=np.flatnonzero(qs.answer_format.iloc[valid].values==fmt)
            if not len(b):continue
            vec=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,sublinear_tf=True)
            model=LogisticRegression(C=5,max_iter=300).fit(vec.fit_transform(qs.question.iloc[a]),qs.answer.iloc[a])
            out.loc[b,'answer']=model.predict(vec.transform(qs.question.iloc[valid[b]]))
    if learn:
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.pipeline import make_pipeline
        def answer_features(i):
            r=qs.iloc[i]; q=words(r.question)
            ranks=ranked[i][:5]
            f={f'q.{w}':1 for w in q}
            age=[(pd.Timestamp(r.asked_at)-pd.Timestamp(dates[j])).days for j in ranks]
            f['recent']=sum(a<=7 for a in age)/5
            for k in [0,1,2]:
                j=ranks[k]
                f['agebin'+str(k)+':'+str(int(np.log1p(age[k])))]=1
                for w in words(texts[j]):
                    if w in {'плани','обеща','закон','завер','отмен','прошл','состо','откры','перен','будет','начал','введе','готов','подпи','пройд','появи'}:
                        f['e'+str(k)+w]=1
            return f
        # Train answer models on raw retrieval, never on an in-fold evidence label.
        for fmt in ['yesno','status']:
            sel=[i for i in train if qs.answer_format.iloc[i]==fmt]
            positions=[k for k,i in enumerate(valid) if qs.answer_format.iloc[i]==fmt]
            clf=make_pipeline(DictVectorizer(),LogisticRegression(C=.4,max_iter=300))
            clf.fit([answer_features(i) for i in sel],qs.answer.iloc[sel])
            out.loc[positions,'answer']=clf.predict([answer_features(valid[k]) for k in positions])
    return out
groups=tr.merge(pd.read_csv(data/'train_groups.csv'),on='qid',validate='1:1')['group']
gold=score.load_gold([str(data/'train.csv')])
scores=[]
for learn in (True,):
    pred=pd.concat([run(a,b,learn) for a,b in GroupKFold(4).split(tr,groups=groups)])
    pred.to_csv(root/'hybrid-oof.csv',index=False)
    p={r.qid:dict(answer=r.answer,evidence=r.evidence.split()) for r in pred.itertuples()}
    result=score.summarize([score.score_item(g,p[g['id']]) for g in gold])
    scores.append(result['S']);print(learn,result['S'],result['level'],flush=True)
    out=run(np.arange(len(tr)),np.arange(len(tr),len(qs)),learn).set_index('qid').loc[sample.qid].reset_index()
    assert out.qid.is_unique and out.notna().all().all() and list(out)==list(sample)
    out.to_csv(root/('hybrid.csv' if learn else 'baseline.csv'),index=False)

np.savez(root/'retrieval-candidates.npz',idx=idx,ranking=ranking)
