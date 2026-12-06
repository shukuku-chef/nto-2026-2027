"""Learn query embeddings against the immutable dated document index, using held-out stories."""
from pathlib import Path
import random
import sys
import re
import math
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModel
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from safetensors.torch import save_file
import joblib

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'));import score
tr,te=[pd.read_csv(root/'data'/f'{k}.csv',dtype=str,keep_default_na=False) for k in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True);n=len(tr)
groups=tr.merge(pd.read_csv(root/'data/train_groups.csv'),on='qid')['group']
cor=pd.read_parquet(root/'data/corpus.parquet')
ids=cor.post_id.astype(int).to_numpy()
idmap={v:i for i,v in enumerate(ids)}
day=cor.date.to_numpy(dtype='datetime64[D]').astype(int)
asked=qs.asked_at.to_numpy(dtype='datetime64[D]').astype(int)
positives=[{idmap[int(v)] for v in r.evidence.split() if day[idmap[int(v)]]<=asked[i]} for i,r in enumerate(tr.itertuples())]
base=np.load(root/'retrieval-candidates.npz');initial=base['idx'];prior=base['ranking']
mm=np.load(root/'e5-vectors.npy',mmap_mode='r')
dev='cuda' if torch.cuda.is_available() else 'cpu'
docs=torch.from_numpy(np.array(mm[len(qs):],copy=True)).to(dev)
orig=torch.from_numpy(np.array(mm[:len(qs)],copy=True)).to(dev)
tok=AutoTokenizer.from_pretrained(root/'e5-fp16',local_files_only=True)
text=['query: '+q for q in qs.question]
def embed(model,ix):
    batch=tok([text[i] for i in ix],padding=True,truncation=True,max_length=160,return_tensors='pt').to(dev)
    with torch.autocast(dev,enabled=dev=='cuda'):
        h=model(**batch).last_hidden_state
        pooled=(h*batch.attention_mask[:,:,None]).sum(1)/batch.attention_mask.sum(1,keepdim=True)
    return torch.nn.functional.normalize(pooled.float(),dim=1)
def fit_queries(fit,held,fold):
    path=root/f'dense-tuned-fold-{fold}.npy'
    if path.exists():return np.load(path)
    rng=np.random.default_rng(42+fold);random.seed(42+fold);torch.manual_seed(42+fold)
    model=AutoModel.from_pretrained(root/'e5-fp16',local_files_only=True).float()
    model.requires_grad_(False)
    for layer in model.encoder.layer[-5:]:layer.requires_grad_(True)
    model.to(dev)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1.2e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    chosen=np.asarray([i for i in fit if positives[i]])
    held_preds=[]
    for epoch in range(7):
        model.train();order=rng.permutation(chosen)
        for start in range(0,len(order),16):
            ix=order[start:start+16];candidates=[]
            for i in ix:
                pos=np.asarray(sorted(positives[i]))
                candidates.extend(rng.choice(pos,min(4,len(pos)),replace=False))
                neg=np.array([j for j in initial[i] if j not in positives[i]],dtype=int)
                if len(neg):candidates.extend(rng.choice(neg,min(8,len(neg)),replace=False))
            c=np.unique(candidates)
            valid=torch.as_tensor(day[c][None,:]<=asked[ix,None],device=dev)
            pos=torch.as_tensor(np.asarray([[j in positives[i] for j in c] for i in ix]),device=dev)
            q=embed(model,ix)
            logits=(q@docs[c].T)/.035
            logp=logits-torch.logsumexp(logits.masked_fill(~valid,-1e5),dim=1,keepdim=True)
            # Uniform mass on correct dated posts helps coverage of multi-post histories.
            loss=-(logp*pos).sum(1).div(pos.sum(1)).mean()+.25*(1-(q*orig[ix]).sum(1)).mean()
            opt.zero_grad(set_to_none=True);scaler.scale(loss).backward()
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(opt);scaler.update()
        if epoch in (2,4,6):
            model.eval()
            with torch.inference_mode():held_preds.append(torch.cat([embed(model,held[k:k+24]).cpu() for k in range(0,len(held),24)]).numpy())
            if fold==4:
                saved={k:v.detach().cpu().half().contiguous() for k,v in model.named_parameters() if v.requires_grad}
                save_file(saved,str(root/f'dense-query-epoch{epoch+1}.safetensors'))
    result=np.mean(held_preds,axis=0)
    result/=np.linalg.norm(result,axis=1,keepdims=True)
    np.save(path,result)
    print('adapted query fold',fold,len(held),flush=True)
    return result
if '--save-final-queries' in sys.argv:
    fit_queries(np.arange(n),np.arange(n,len(qs)),4)
    raise SystemExit(0)
folds=list(GroupKFold(4).split(tr,groups=groups))
learned=np.zeros((len(qs),docs.shape[1]),dtype='f')
for fold,(fit,held) in enumerate(folds):learned[held]=fit_queries(fit,held,fold)
idx_test=np.arange(n,len(qs));learned[n:]=fit_queries(np.arange(n),idx_test,4)
def stems(s):return {w[:5] for w in re.findall(r'\w{2,}',s.lower().replace('ё','е'))}
doc_terms={}
features=[];ixs=[];labels=[]
day_tensor=torch.as_tensor(day,device=dev)
for i,r in enumerate(qs.itertuples()):
    a=docs@orig[i];b=docs@torch.as_tensor(learned[i],device=dev)
    mask=day_tensor>asked[i]
    a[mask]=-5;b[mask]=-5
    hybrid=.55*b+.45*a
    c=np.unique(np.concatenate([initial[i],*(s.topk(100).indices.cpu().numpy() for s in (a,b,hybrid))]))
    v=[s[c].cpu().numpy() for s in (a,b,hybrid)]
    rank0={j:k for k,j in enumerate(initial[i])}
    q=stems(r.question)
    feats=[]
    for val in v:feats.extend([val,val-val.max(),np.argsort(np.argsort(-val,kind='stable'),kind='stable')])
    age=asked[i]-day[c]
    overlap=[];title=[];options=[]
    for j in c:
        if j not in doc_terms:doc_terms[j]=stems(cor.text.iloc[j]),stems(cor.text.iloc[j][:140])
        t,h=doc_terms[j]
        overlap.append(len(q&t)/max(1,len(q)));title.append(len(q&h));options.append(len(t))
    feats.extend([overlap,title,options,age,np.log1p(age),[rank0.get(j,80) for j in c]])
    features.append(np.column_stack(feats).astype('f'));ixs.append(c)
    if i<n:labels.append(np.isin(c,list(positives[i])))
    if (i+1)%300==0:print('candidate set',i+1,flush=True)
order={}
def rerank(fit,held,final=False):
    model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,min_samples_leaf=35,l2_regularization=8,random_state=42)
    model.fit(np.vstack([features[i] for i in fit]),np.concatenate([labels[i] for i in fit]))
    if final:joblib.dump(model,root/'dense-tuned-ranker.joblib',compress=3)
    for i in held:
        p=model.predict_proba(features[i])[:,1];order[i]=ixs[i][np.argsort(-p,kind='stable')[:5]]
for fit,held in folds:rerank(fit,held)
rerank(np.arange(n),idx_test,True)
ret=pd.concat([pd.read_csv(root/f,dtype=str,keep_default_na=False) for f in ['hybrid-oof.csv','hybrid.csv']]).set_index('qid').loc[qs.qid].reset_index()
ret.evidence=[' '.join(map(str,ids[order[i]])) for i in range(len(qs))]
ret.iloc[:n].to_csv(root/'dense-tuned-oof.csv',index=False);ret.iloc[n:].to_csv(root/'dense-tuned.csv',index=False)
gold=score.load_gold([str(root/'data/train.csv')])
rr=[score.score_item(g,dict(answer=r.answer,evidence=r.evidence.split())) for g,r in zip(gold,ret.itertuples())]
print('dense-tuned AP and score',np.average([r['e'] for r in rr],weights=[r['w'] for r in rr]),score.total(rr),flush=True)
