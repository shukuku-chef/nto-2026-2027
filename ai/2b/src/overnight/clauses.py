"""Look up each event in a comparison and each option of a choice question."""
from pathlib import Path
import argparse
import json
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold

from compare import read, compare

here = Path(__file__).resolve().parent
base = here.parent
data = here/'data'
sys.path.insert(0,str(data))
import score

def terms(text):
    return [w[:5] for w in re.findall(r'[а-яa-z0-9]+',text.lower().replace('ё','е')) if len(w)>1]

def clauses(r):
    question = r.question
    if r.answer_format=='choice':
        return [s[2:].strip() for s in json.loads(r.options) if len(s)>2][:4]
    quoted = re.findall(r'[«"]([^»"]{5,90})[»"]',question)
    parts = re.split(r',|;|\b(?:между|после того как|с момента|по сравнению с|до того как|и когда|когда|или|и)\b',question,flags=re.I)
    parts = [s.strip(' .?!—-') for s in parts if len(terms(s))>=3 and s.strip()!=question.strip()]
    return list(dict.fromkeys(quoted+parts))[:4]

def top(vals,k):
    k = min(len(vals),k)
    ix = np.argpartition(-vals,k-1)[:k]
    return ix[np.argsort(-vals[ix],kind='stable')]

def rank(vals):
    return np.argsort(np.argsort(-vals,kind='stable'),kind='stable')

def encode(pieces):
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(2)
    model = AutoModel.from_pretrained(base/'e5-fp16',local_files_only=True).float().eval()
    tok = AutoTokenizer.from_pretrained(base/'e5-fp16',local_files_only=True)
    vectors = []
    with torch.inference_mode():
        for start in range(0,len(pieces),32):
            inputs = tok(['query: '+v for v in pieces[start:start+32]],return_tensors='pt',
                         truncation=True,max_length=96,padding=True)
            states = model(**inputs).last_hidden_state
            mask = inputs.attention_mask[:,:,None]
            pooled = (states*mask).sum(1)/mask.sum(1)
            vectors.extend(torch.nn.functional.normalize(pooled,dim=1).numpy())
    return np.array(vectors)

train,test = [read(data/f'{part}.csv') for part in ('train','test')]
q = pd.concat([train,test])
parser=argparse.ArgumentParser()
parser.add_argument('--plans',type=Path)
args=parser.parse_args()
stem='clauses'
if args.plans:
    prompts={x['qid']:x['queries'] for x in map(json.loads,args.plans.read_text().splitlines())}
    pieces=[prompts[k] for k in q.index]
    stem='expanded'
else:
    pieces=[clauses(r) for r in q.itertuples()]
texts = sorted({s for row in pieces for s in row})
if not (here/(stem+'-vectors.npy')).exists():
    np.save(here/(stem+'-vectors.npy'),encode(texts))
query_parts = dict(zip(texts,np.load(here/(stem+'-vectors.npy')),strict=True))
cor = pd.read_parquet(data/'corpus.parquet')
day = pd.to_datetime(cor.date).values.astype('datetime64[D]').astype(int)
pids = cor.post_id.to_numpy()
channel = pd.factorize(cor.channel)[0]
vec = CountVectorizer(analyzer=terms,min_df=2,dtype=np.float32)
mat = vec.fit_transform(cor.text.fillna(''))
dl = np.asarray(mat.sum(1)).ravel()
idf = np.log1p((len(cor)-mat.getnnz(axis=0)+.5)/(mat.getnnz(axis=0)+.5))
mat.data = (mat.data*2.2/(mat.data+np.repeat(1.2*(.35+.65*dl/dl.mean()),np.diff(mat.indptr)))*idf[mat.indices]).astype('f')
mat = mat.tocsc()
def lexical(s):
    ix = vec.transform([s]).indices
    return np.asarray(mat[:,ix].sum(1)).ravel()

v = np.load(base/'e5-vectors.npy',mmap_mode='r')
docs = v[len(q):]
fixed = np.load(base/'retrieval-candidates.npz')['idx']
gold = score.load_gold([str(data/'train.csv')])
features,ids,labels = [],[],[]
for i,r in enumerate(q.itertuples()):
    age = np.datetime64(r.asked_at,'D').astype(int)-day
    allowed = np.flatnonzero(age>=0)
    if not len(allowed):
        features.append(None)
        ids.append(np.array([],dtype=int))
        labels.append([])
        continue
    parts = pieces[i]
    vectors = np.stack([v[i],*[query_parts[t] for t in parts]],axis=1)
    dense = docs @ vectors
    lex = np.column_stack([lexical(t) for t in [r.question,*parts]])
    seeds = [fixed[i][age[fixed[i]]>=0]]
    def add(pool,s,k):
        if len(pool): seeds.append(pool[top(s[pool],k)])
    for pool in (allowed,allowed[age[allowed]<=45]):
        for a,b in zip(dense.T,lex.T):
            add(pool,a,36)
            add(pool,b,36)
            add(pool,.5*a+.5*dense[:,0],22)
    ix = np.unique(np.concatenate(seeds))
    d,l = dense[ix],lex[ix]
    dr,lr = rank(d[:,0]),rank(l[:,0])
    fusion = 1/(8+dr)+1/(8+lr)
    anchors = top(fusion*(.55+.45*np.exp(-age[ix]/24)),5)
    cosine = docs[ix]@docs[ix[anchors]].T
    cosine[ix[:,None]==ix[anchors]] = 0
    delta = abs(age[ix,None]-age[ix[anchors]])
    x = [d[:,0],l[:,0],dr,lr,fusion,age[ix],np.log1p(age[ix]),dl[ix],
         cosine.max(1),(cosine*np.exp(-delta/15)).max(1),
         (channel[ix,None]==channel[ix[anchors]]).sum(1),np.full(len(ix),len(parts))]
    for m in (d,l):
        other = m[:,1:] if parts else m
        ranks = np.stack([rank(col) for col in other.T],axis=1)
        x += [other.max(1),other.min(1),other.mean(1),other.std(1),
              ranks.min(1),ranks.mean(1),(ranks<8).sum(1)]
    for fmt in ('number','date','status','yesno','choice'):
        x.append(np.full(len(ix),fmt==r.answer_format))
    qt = set(terms(r.question))
    title = []
    for j in ix:
        text = cor.text.iat[j] or ''
        st = set(terms(text))
        hit = st & qt
        title.append([len(hit),sum(idf[vec.vocabulary_[w]] for w in hit if w in vec.vocabulary_),
                      len(qt & set(terms(text[:180]))),len(st)])
    features.append(np.column_stack([*x,*np.array(title).T]).astype('f'))
    ids.append(pids[ix])
    labels.append(np.isin(pids[ix],gold[i]['_G']) if i<len(train) else [])
    if (i+1)%200==0: print('retrieved',i+1,flush=True)
groups = read(data/'train_groups.csv').loc[train.index,'group']
folds = list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
evidence = np.full(len(q),'',dtype=object)
for fit,held in folds:
    rows = [i for i in fit if features[i] is not None]
    model = HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=40,
                                           l2_regularization=7,random_state=42)
    model.fit(np.vstack([features[i] for i in rows]),np.concatenate([labels[i] for i in rows]))
    for i in held:
        if features[i] is not None:
            prob = model.predict_proba(features[i])[:,1]
            evidence[i] = ' '.join(map(str,ids[i][top(prob,5)]))
for subset,s in [(train,'-oof'),(test,'')]:
    pred = read(base/('arithmetic-dense'+s+'.csv')).loc[subset.index]
    pred.evidence = evidence[:len(train)] if s else evidence[len(train):]
    pred.to_csv(here/(stem+s+'.csv'))
compare(base/'arithmetic-dense-oof.csv',here/(stem+'-oof.csv'))
