"""Learn a relevance adjustment for dated full-archive E5 search."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")/"contrastive-retrieval"
SEED = 7053
MIX = (0.,.20,.50,.85,1.30)
DEPTH = 72


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)


def rank(values, allowed, depth=DEPTH):
    if len(allowed)>depth:
        order=np.argpartition(-values[allowed],depth-1)[:depth]
        allowed=allowed[order]
    return allowed[np.lexsort((allowed,-values[allowed]))]


def fit_query_encoder(fit,query,docs,truth,baseline,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    encoder=nn.Sequential(nn.Linear(query.shape[1],40,bias=False),nn.Tanh(),
                          nn.Linear(40,query.shape[1],bias=False))
    nn.init.zeros_(encoder[-1].weight)
    opt=torch.optim.AdamW(encoder.parameters(),lr=.004,weight_decay=.08)
    relevant={i:set(truth[i]) for i in fit if len(truth[i])}
    negatives={i:[p for p in baseline[i] if p not in refs] for i,refs in relevant.items()}
    training = [i for i,negative in negatives.items() if negative]
    qt=torch.from_numpy(query)
    xt=torch.from_numpy(docs)
    for _ in range(7):
        idx=rng.permutation(training)
        for start in range(0,len(idx),24):
            rows=idx[start:start+24]
            all_pos=[]
            all_neg=[]
            for i in rows:
                pos=truth[i]
                negative=negatives[i]
                hard=negative[:12]
                if len(hard)<12:
                    hard=rng.choice(hard,size=12,replace=True)
                other=negative[12:] or negative
                pick=rng.choice(other,size=8,replace=len(other)<8)
                all_pos.append(rng.choice(pos,size=3,replace=len(pos)<3))
                all_neg.append(np.r_[hard,pick])
            question=qt[rows]
            prediction=encoder(question)
            projected=F.normalize(question+prediction,dim=1)
            positive=xt[np.array(all_pos)]
            negative=xt[np.array(all_neg)]
            good=torch.einsum("bnd,bd->bn",positive,projected)
            bad=torch.einsum("bnd,bd->bn",negative,projected)
            loss=F.softplus(28.*(bad[:,None,:]-good[:,:,None])+.35).mean()
            loss=loss+.85*prediction.square().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.inference_mode():
        return encoder(qt).numpy()


def retrieval_utility(items,refs):
    hits = 0
    ap = 0.
    for pos,p in enumerate(items[:5],1):
        if p in refs:
            hits+=1
            ap+=hits/pos
    return .35*bool(hits)+.30*ap/min(len(refs),5)


def valid_folds(train,groups,folder):
    if folder is not None:
        folder=str(folder)
        sys.path.insert(0,str(next(INPUT.rglob("split_by_ids.py")).parent))
        from split_by_ids import reader_folds
        return reader_folds(train,groups,folder)
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(4).split(train,groups=groups))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["level","answer","evidence"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    official={item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    capsule=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b"
    vectors=np.load(capsule/"e5-vectors.npy",mmap_mode="r")
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"])
    assert len(vectors)==len(qs)+len(posts) and posts.post_id.is_unique
    query=normalize(np.array(vectors[:len(qs)],dtype=np.float32))
    docs=normalize(np.array(vectors[len(qs):],dtype=np.float32))
    pid=posts.post_id.to_numpy()
    id_position={p:i for i,p in enumerate(pid)}
    asked=pd.to_datetime(qs.asked_at).to_numpy(dtype="datetime64[D]")
    published=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    truth=[np.array([id_position[p] for p in official[k]["_G"]],dtype=int) for k in train.index]
    truth=[np.unique(ids) for ids in truth]
    refs=[set(x) for x in truth]
    weights=np.array([official[k]["_w"] for k in train.index])
    assert all((published[ids]<=asked[i]).all() for i,ids in enumerate(truth))
    baseline={}
    for start in range(0,len(qs),32):
        idx=range(start,min(start+32,len(qs)))
        batch=(docs@query[list(idx)].T).T
        for i,sim in zip(idx,batch):
            baseline[i]=rank(sim,np.flatnonzero(published<=asked[i]))
    print("NTO_CONTRASTIVE_BASELINE",len(baseline),flush=True)

    def retrieve(indices,offset,mixes):
        for start in range(0,len(indices),24):
            ids=indices[start:start+24]
            signal=(docs@query[ids].T).T
            residual=(docs@offset[ids].T).T
            for i,s,r in zip(ids,signal,residual):
                allowed=np.flatnonzero(published<=asked[i])
                yield i,{alpha:baseline[i] if alpha==0 else rank(s+alpha*r,allowed) for alpha in mixes}

    outputs={}
    fold_log=[]
    fold_manifest=next(INPUT.rglob("four-ids-0.json"),None)
    folds=valid_folds(train,groups,fold_manifest.parent if fold_manifest else None)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    for fold,(fit,held) in enumerate(folds):
        inner=GroupShuffleSplit(1,test_size=.27,random_state=SEED+fold)
        a,b=next(inner.split(fit,groups=groups.iloc[fit]))
        offset=fit_query_encoder(fit[a],query,docs,truth,baseline,SEED+fold)
        gains={alpha:0. for alpha in MIX}
        for i,answers in retrieve(fit[b],offset,MIX):
            if not refs[i]:
                continue
            for mix,order in answers.items():
                gains[mix]+=weights[i]*retrieval_utility(order,refs[i])
        alpha=max(MIX,key=lambda mix:(gains[mix],-mix))
        shifted=fit_query_encoder(fit,query,docs,truth,baseline,SEED+200+fold)
        for i,ranks in retrieve(held,shifted,(alpha,.50)):
            best=ranks[alpha]
            fixed=ranks[.50]
            prior=baseline[i]
            assert (published[best]<=asked[i]).all()
            outputs[qs.index[i]]={"dense":list(map(int,pid[prior])),"adapted":list(map(int,pid[best])),
                                  "fixed":list(map(int,pid[fixed]))}
        fold_log.append(dict(fold=fold,alpha=alpha,inner_utility=gains,held=len(held),fit=len(fit)))
        print("NTO_CONTRASTIVE_FOLD",fold,alpha,flush=True)

    payload=json.dumps(outputs,sort_keys=True).encode()
    (OUT/"ranks.json").write_bytes(payload)
    report={"sha256":sha256(payload).hexdigest(),"folds":fold_log,"coverage":{}}
    counters=defaultdict(lambda:np.zeros(6))
    for i,k in enumerate(train.index):
        if not refs[i]:
            continue
        target=set(pid[truth[i]])
        item=official[k]
        for method,r in outputs[k].items():
            row=np.array([1.,bool(target&set(r[:5])),bool(target&set(r[:24])),bool(target&set(r[:48])),
                         score.ap5(r[:5],target),retrieval_utility(r,target)])*weights[i]
            for key in ("all",item["level"],item["answer_format"],f"{item['level']}/{item['answer_format']}"):
                counters[key,method]+=row
    for (key,method),(weight,*nums) in counters.items():
        report["coverage"].setdefault(key,{})[method]=dict(zip(
             ("hit5","hit24","hit48","AP5","evidence_utility"),[100*x/weight for x in nums]))
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CONTRASTIVE_RESULT",json.dumps(report["coverage"]["all"]),flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(3):
        run()
