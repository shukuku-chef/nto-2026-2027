"""Search with the saved paraphrases and the original question."""
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from compare import read, score

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
base=pd.concat([read(root/f'token-pair-reranked{s}.csv') for s in ('-oof','')]).loc[questions.index]
posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text'])
post_ids=posts.post_id.to_numpy()
days=pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]')
data=root.parent
cached=np.load(data/'e5-vectors.npy',mmap_mode='r')
emb=cached[len(questions):]
assert len(emb)==len(posts)
plan={r['qid']:r['queries'] for r in map(json.loads,(root/'query-plan.jsonl').read_text().splitlines())}
assert plan.keys()==set(questions.index)

def terms(s):
    return [t[:6] for t in re.findall(r'[а-яa-z0-9]{2,}', s.lower().replace('ё','е'))]

texts=[]
windows=[]
for r in questions.itertuples():
    clean=[' '.join(s.split())[:220] for s in plan[r.Index] if isinstance(s,str) and len(terms(s))>=2]
    choices=list(dict.fromkeys([r.question,*clean]))[:4]
    windows.append(slice(len(texts),len(texts)+len(choices)))
    texts.extend(choices)

tok=AutoTokenizer.from_pretrained(data/'e5-fp16',local_files_only=True)
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
opts.inter_op_num_threads=1
model=ort.InferenceSession(str(data/'weights/model_qint8_avx512_vnni.onnx'),sess_options=opts,
                             providers=['CPUExecutionProvider'])
required={v.name for v in model.get_inputs()}
vec=[]
for start in range(0,len(texts),24):
    chunk=texts[start:start+24]
    batch=tok(['query: '+t for t in chunk],padding=True,truncation=True,max_length=96,return_tensors='np')
    mask=batch.attention_mask
    inp=dict(input_ids=batch.input_ids,attention_mask=mask,token_type_ids=np.zeros_like(mask))
    h=model.run(None,{k:inp[k] for k in required})[0]
    v=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
    v/=np.linalg.norm(v,axis=1,keepdims=True).clip(1e-8)
    vec.extend(v.astype('float32'))
vec=np.array(vec)
vectorizer=TfidfVectorizer(analyzer=terms,min_df=2,max_df=.9,dtype=np.float32,sublinear_tf=True)
mat=vectorizer.fit_transform(posts.text.fillna(''))
lex=vectorizer.transform(texts)
print('Embedded',len(texts),'queries',flush=True)

def top(s, allowed, n):
    k=min(n,len(allowed))
    if not k:return np.array([],dtype='int32')
    ix=np.argpartition(-s[allowed],k-1)[:k]
    selected=allowed[ix]
    return selected[np.argsort(-s[selected],kind='stable')]

results={}
out=base.copy()
old_ids=np.load(data/'retrieval-candidates.npz')['idx']
g=score.load_gold([str(root/'data/train.csv')])
recall=np.zeros(4,dtype='int32')
for i,r in enumerate(questions.itertuples()):
    sl=windows[i]
    sem=emb@vec[sl].T
    exact=(mat@lex[sl].T).toarray()
    allowed=np.flatnonzero(days<=np.datetime64(r.asked_at,'D'))
    origin=top(.72*sem[:,0]+.28*exact[:,0],allowed,12)
    choices=[]
    votes={}
    for j in range(sem.shape[1]):
        combined=.65*sem[:,j]+.15*sem[:,0]+.20*exact[:,j]
        retrieved=top(combined,allowed,20)
        choices.append([int(post_ids[p]) for p in retrieved])
        for k,pos in enumerate(retrieved):
            pid=int(post_ids[pos])
            votes[pid]=votes.get(pid,0)+(1.1 if j==0 else .9)/(3+k)
    for k,pos in enumerate(origin):
        pid=int(post_ids[pos])
        votes[pid]=votes.get(pid,0)+.45/(3+k)
    ranked=sorted(votes,key=votes.get,reverse=True)
    if ranked:
        out.iat[i,out.columns.get_loc('evidence')]=' '.join(map(str,ranked[:5]))
    results[r.Index]=dict(rank=ranked[:42],lists=choices)
    if i<len(train) and g[i]['_G']:
        gold_ids=set(g[i]['_G'])
        prior={int(posts.post_id.iat[p]) for p in old_ids[i] if p>=0}
        recall+=np.array([bool(prior&gold_ids),bool(set(ranked[:42])&gold_ids),
                          bool((prior|set(ranked[:42]))&gold_ids),
                          bool(set(ranked[:42])&gold_ids and not prior&gold_ids)],dtype='int32')
    if (i+1)%200==0:print('Searched',i+1,flush=True)
print('Questions with evidence in old, new, either, new alone:',recall.tolist(),flush=True)
for table,suffix in [(train,'-oof'),(test,'')]:
    out.loc[table.index].to_csv(root/f'planned-search{suffix}.csv')
(root/'checks/planned-search-lists.json').write_text(json.dumps(results))
