"""Use the published query encoder checkpoints and the fitted document ranker on new questions."""
import argparse
from pathlib import Path
import re
import sys
import joblib
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

parser=argparse.ArgumentParser()
parser.add_argument('workspace',type=Path)
parser.add_argument('retriever',type=Path)
args=parser.parse_args()
root=args.workspace
data=root/'data'
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train=read(data/'train.csv')
test=read(data/'test.csv')
cor=pd.read_parquet(data/'corpus.parquet')
day=cor.date.to_numpy(dtype='datetime64[D]').astype(int)
asked=test.asked_at.to_numpy(dtype='datetime64[D]').astype(int)
emb=np.load(root/'e5-vectors.npy',mmap_mode='r')
device='cuda' if torch.cuda.is_available() else 'cpu'
base=root/'e5-fp16'
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
model=AutoModel.from_pretrained(base,dtype=torch.float32,local_files_only=True).to(device).eval()
checkpoints=[]
with torch.inference_mode():
    for k in (3,5,7):
        state=load_file(str(args.retriever/f'dense-query-epoch{k}.safetensors'))
        loaded=model.load_state_dict(state,strict=False)
        assert not loaded.unexpected_keys and state
        output=[]
        for start in range(0,len(test),24):
            text=['query: '+v for v in test.question.iloc[start:start+24]]
            inp=tok(text,padding=True,truncation=True,max_length=160,return_tensors='pt').to(device)
            with torch.autocast(device,enabled=device=='cuda'):
                h=model(**inp).last_hidden_state
                pooled=(h*inp.attention_mask[:,:,None]).sum(1)/inp.attention_mask.sum(1,keepdim=True)
            output.append(torch.nn.functional.normalize(pooled.float(),dim=1).cpu().numpy())
        checkpoints.append(np.vstack(output))
query=np.mean(checkpoints,axis=0)
query/=np.linalg.norm(query,axis=1,keepdims=True)
del model
from sklearn._loss import _loss
sys.modules.setdefault('_loss',_loss)
ranker=joblib.load(args.retriever/'dense-tuned-ranker.joblib')
initial=np.load(root/'retrieval-candidates.npz')['idx'][len(train):]
docs=torch.from_numpy(np.array(emb[len(train)+len(test):],copy=True)).to(device)
orig=torch.from_numpy(np.array(emb[len(train):len(train)+len(test)],copy=True)).to(device)
pids=cor.post_id.to_numpy()
def terms(s):return {w[:5] for w in re.findall(r'\w{2,}',s.lower())}
pred=read(root/'hybrid.csv').loc[test.index]
for i,r in enumerate(test.itertuples()):
    permitted=day<=asked[i]
    if not permitted.any():
        pred.loc[r.Index]=['no_info','']
        continue
    a=docs@orig[i]
    b=docs@torch.as_tensor(query[i],device=device)
    mask=torch.as_tensor(~permitted,device=device)
    a[mask]=b[mask]=-5
    scores=[a,b,.55*b+.45*a]
    count=min(100,int(permitted.sum()))
    ix=np.unique(np.concatenate([initial[i][permitted[initial[i]]],*[s.topk(count).indices.cpu().numpy() for s in scores]]))
    features=[]
    for s in scores:
        t=s[ix].cpu().numpy()
        features.extend([t,t-t.max(),np.argsort(np.argsort(-t,kind='stable'),kind='stable')])
    qt=terms(r.question)
    words=[terms(cor.text.iat[j]) for j in ix]
    age=asked[i]-day[ix]
    ranks={j:k for k,j in enumerate(initial[i])}
    features += [[len(qt&t)/max(1,len(qt)) for t in words],[len(qt&terms(cor.text.iat[j][:140])) for j in ix],
                 [len(t) for t in words],age,np.log1p(age),[ranks.get(j,80) for j in ix]]
    prob=ranker.predict_proba(np.column_stack(features).astype('f'))[:,1]
    ev=ix[np.argsort(-prob,kind='stable')[:5]]
    assert permitted[ev].all()
    pred.at[r.Index,'evidence']=' '.join(map(str,pids[ev]))
pred.to_csv(root/'dense.csv')
