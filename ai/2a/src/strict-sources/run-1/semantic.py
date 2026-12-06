from pathlib import Path
import re
import difflib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from scipy.special import softmax

root = Path(__file__).resolve().parent
train, test, sample = [pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
df = pd.concat([train,test], ignore_index=True)
def tokenize(s):
    return re.findall(r'⟦[^⟧]+⟧|[а-яёa-z]+|\d+', s.lower().replace('ё','е'))
def pair(post, claim):
    p, c = tokenize(post), tokenize(claim)
    feats = [len(p),len(c),len(set(c)),float(claim.lower() in post.lower())]
    for size in (99,5,4,3):
        a,b=[set(w[:size] for w in v) for v in (p,c)]
        feats.extend([len(b-a),len(a&b)/max(1,len(b))])
    for pattern in [r'^\d',r'^⟦',r'.{6}',r'^[А-ЯЁ]']:
        seq=re.findall(r'[А-ЯЁ][а-яё]+',claim) if pattern.endswith('Ё]') else [w for w in c if re.match(pattern,w)]
        feats.extend([len(seq),sum(w.lower() not in post.lower() for w in seq)])
    match=difflib.SequenceMatcher(None,p,c,autojunk=False)
    blocks=match.get_matching_blocks()
    feats.extend([max(x.size for x in blocks),sum(x.size for x in blocks)/max(1,len(c))])
    return feats
features=np.array([pair(t,c) for t,c in zip(df.text,df.claim)])
# Compare lexical support among claims about the same observed post.
relative=pd.DataFrame(features).groupby(df.text).rank(pct=True).to_numpy()
x=np.column_stack([features,relative])
from sibling import sibling_features
x=np.column_stack([x,sibling_features(df,tokenize)])
nli=np.load(root/'nli.npy')
nli_rank=pd.DataFrame(nli).groupby(df.text).rank(pct=True).to_numpy()
x=np.column_stack([x,nli,nli_rank])
enc=LabelEncoder()
y=enc.fit_transform(train.label)
n=len(train)
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(train,y,train.text))
from edits import edit_documents
edits=np.array(edit_documents(df,tokenize))
def predict(tr,va):
    vec=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,sublinear_tf=True)
    a=vec.fit_transform(df.claim.iloc[tr])
    svm=LinearSVC(C=1,random_state=42).fit(a,y[tr])
    lex=softmax(svm.decision_function(vec.transform(df.claim.iloc[va]))*2,axis=1)
    model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,l2_regularization=2,random_state=42)
    probs=model.fit(x[tr],y[tr]).predict_proba(x[va])
    vec=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,min_df=2,sublinear_tf=True)
    a=vec.fit_transform(edits[tr])
    clf=LinearSVC(C=.5,random_state=42).fit(a,y[tr])
    cond=softmax(clf.decision_function(vec.transform(edits[va]))*2,axis=1)
    return cond,probs
oof=np.zeros((2,n,3))
for tr,va in folds:
    oof[:,va]=predict(tr,va)
weights=[0,.15,.3,.5,.7,1]
def blend(ps,w):
    return (np.log(ps[0]+1e-9)*w+np.log(ps[1]+1e-9)*(1-w)).argmax(axis=1)
scores=[100*f1_score(y,blend(oof,w),average='macro') for w in weights]
print(dict(zip(weights,scores)),flush=True)
ps=predict(np.arange(n),np.arange(n,len(df)))
np.savez(root/'semantic-scores.npz',oof=oof,test=ps,weights=weights[np.argmax(scores)])
for name,w in [('semantic',weights[np.argmax(scores)])]:
    out=test[['id']].assign(label=enc.inverse_transform(blend(ps,w))).set_index('id').loc[sample.id].reset_index()
    assert list(out)==list(sample) and out.id.is_unique and set(out.id)==set(test.id) and out.notna().all().all() and set(out.label)<=set(enc.classes_)
    out.to_csv(root/f'{name}.csv',index=False)
