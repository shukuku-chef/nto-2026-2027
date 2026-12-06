"""Learn separate search queries for the two endpoints of a duration."""
import argparse
from itertools import product
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from compare import read, score
from interval_pool import by_id, dates, duration, events, posts, proposals, questions, root, train

groups=read(root/'data/train_groups.csv').loc[train.index,'group']
programs=json.loads((root/'program-targets-train.json').read_text())
linked=json.loads((root/'linked-posts.json').read_text())
vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
raw=np.load(root.parent/'retrieval-candidates.npz')['idx']
assert len(vectors)==len(questions)+len(posts)
publications=dates.astype('int64')
public_id=posts.post_id.to_numpy()


def prompt(question, side):
    a,b=events(question)
    if side==0:
        return f'{a}. Первое событие в вопросе: {question}'
    return f'{b}. Второе событие в вопросе: {question}'


def title(text):
    text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',text)
    lines=re.split(r'(?<=[.!?])\s+|\n+',text)
    best=next((x for x in lines if len(x.split())>=5),text)
    return ' '.join(best.split()[:18])


def documents(qid,side):
    i=questions.index.get_loc(qid)
    row=questions.loc[qid]
    bound=np.datetime64(row.asked_at,'D')
    pooled=[*by_id.get_indexer(linked.get(qid,[[],[]])[side]),*raw[i]]
    return [int(j) for j in dict.fromkeys(pooled) if 0<=j<len(posts) and dates[j]<=bound]


def make_training(indices,synthetic,seed):
    rng=np.random.default_rng(seed)
    examples=[]
    counts={'real':0,'synthetic':0}
    for qid in train.index[indices]:
        r=train.loc[qid]
        pairs=list(dict.fromkeys(tuple(x['posts']) for x in programs.get(qid,[]) if x.get('report_dates')))
        for pair in pairs[:5]:
            positions=by_id.get_indexer(pair)
            assert (positions>=0).all() and (dates[positions]<=np.datetime64(r.asked_at,'D')).all()
            for side,j in enumerate(positions):
                positive={by_id.get_loc(x[side]) for x in pairs}
                wrong=[p for p in documents(qid,side) if p not in positive and p!=positions[1-side]]
                if len(wrong)<13:
                    continue
                negatives=rng.choice(wrong,13,replace=False).tolist()
                negatives.insert(0,int(positions[1-side]))
                examples.append((prompt(r.question,side),int(j),negatives,1.0))
                counts['real']+=1
        if not synthetic or not pairs:
            continue
        pos=by_id.get_indexer(pairs[0]).tolist()
        captions=[title(posts.text.iat[j]) for j in pos]
        if min(map(len,captions))<22:
            continue
        for side in range(2):
            anchor=captions[side]
            opposite=captions[1-side]
            others=[p for p in documents(qid,side) if p not in pos]
            if len(others)<13:
                continue
            for n in range(synthetic):
                word=anchor.split()
                if n%2 and len(word)>8:
                    drop=int(rng.integers(1,len(word)-1))
                    word=word[:drop]+word[drop+1:]
                kept=' '.join(word[:int(rng.integers(max(5,len(word)-5),len(word)+1))])
                query=f'Подбери новость о событии: {kept}. Сравнение с другой новостью: {opposite}.'
                negatives=[pos[1-side],*rng.choice(others,13,replace=False).tolist()]
                examples.append((query,pos[side],negatives,.55))
                counts['synthetic']+=1
    print('Training examples',counts,flush=True)
    return examples


def role_encoding(model,tok,texts,device):
    x=tok(['query: '+t for t in texts],max_length=146,truncation=True,padding=True,
          return_tensors='pt').to(device)
    v=model(**x).last_hidden_state.float()
    mask=x.attention_mask[:,:,None]
    return F.normalize((v*mask).sum(1)/mask.sum(1),dim=-1)


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,default=0,choices=range(4))
    parser.add_argument('--synthetic',type=int,default=6)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    fit,held=list(GroupKFold(4).split(train,groups=groups))[args.fold]
    assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
    seed=3187+args.fold
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.52)
    rng=np.random.default_rng(seed)
    device='cuda'
    base=root.parent/'e5-fp16'
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    model=AutoModel.from_pretrained(base,local_files_only=True,dtype=torch.float32).cuda()
    model.requires_grad_(False)
    for layer in model.encoder.layer[-4:]:
        layer.requires_grad_(True)
    doc=F.normalize(torch.tensor(vectors[len(questions):],device=device,dtype=torch.float32),dim=-1)
    day=torch.tensor(publications,device=device)
    roles={r['qid']:r['scores'] for r in map(json.loads,
          (root/f'checks/event-token-roles-nested-{args.fold}.jsonl').read_text().splitlines())}
    valid=[q for q in train.index[held] if q in roles]
    held_queries=[prompt(train.at[q,'question'],s) for q in valid for s in (0,1)]
    with torch.inference_mode():
        model.eval()
        frozen=role_encoding(model,tok,held_queries,device)
    examples=make_training(fit,args.synthetic,seed)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2.2e-5,weight_decay=.025)
    start=time.monotonic()
    for epoch in range(3):
        model.train()
        order=rng.permutation(len(examples))
        loss_window=[]
        for begin in range(0,len(examples),20):
            batch=[examples[i] for i in order[begin:begin+20]]
            query=role_encoding(model,tok,[r[0] for r in batch],device)
            ids=torch.tensor([[p,*n] for _,p,n,_ in batch],device=device)
            weights=torch.tensor([w for *_,w in batch],device=device)
            sim=torch.einsum('bd,bkd->bk',query,doc[ids])*32
            label=torch.zeros(len(batch),dtype=torch.long,device=device)
            loss=(weights*F.cross_entropy(sim,label,reduction='none')).sum()/weights.sum()
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite endpoint training loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            loss_window.append(float(loss.detach()))
        print('epoch',epoch+1,round(float(np.mean(loss_window)),4),
              'seconds',int(time.monotonic()-start),flush=True)
    model.eval()
    with torch.inference_mode():
        learned=role_encoding(model,tok,held_queries,device)

    def retrieve(qidx,qid,query):
        row=train.loc[qid]
        asked=int(np.datetime64(row.asked_at,'D').astype('int64'))
        idx=questions.index.get_loc(qid)
        broad=torch.tensor(vectors[idx],device=device,dtype=torch.float32)
        base=.23*(doc@broad)
        left,right=(doc@query[2*qidx:2*qidx+2].T).T
        out=[]
        for primary,other in ((left,right),(right,left)):
            blend=.77*primary+base-.16*other
            keys=blend.masked_fill(day>asked,-torch.inf).topk(64).indices.cpu().numpy()
            out.append(list(map(int,public_id[keys])))
        return out

    def audit(table,n):
        supported=0
        coverage=0
        for qid,lists in table.items():
            r=train.loc[qid]
            truth=score.norm(r.answer,'number')[0]
            citations=set(map(int,r.evidence.split()))
            sides=[by_id.get_indexer(ls[:n]) for ls in lists]
            possible=grounded=False
            for a,b in product(*sides):
                if dates[a]<dates[b]:
                    value=duration(pd.Timestamp(dates[a]),pd.Timestamp(dates[b]),r.unit)
                    if score.correct(float(value),truth,'number'):
                        possible=True
                        if public_id[a] in citations and public_id[b] in citations:
                            grounded=True
                            break
            supported+=grounded
            coverage+=possible
        return [supported,coverage]

    reports={'incumbent':{q:[list(map(int,sorted(s,key=s.get,reverse=True))) for s in roles[q]]
                          for q in valid},
             'frozen':{q:retrieve(i,q,frozen) for i,q in enumerate(valid)},
             'adapted':{q:retrieve(i,q,learned) for i,q in enumerate(valid)}}
    reports['union']={q:[list(dict.fromkeys([p for pair in zip(earlier,later) for p in pair]))
                         for earlier,later in zip(reports['incumbent'][q],reports['adapted'][q])]
                       for q in valid}
    results={name:{int(n):audit(table,n) for n in (5,12,24)} for name,table in reports.items()}
    print('Aligned question roles',len(valid),'retrieval counts',results,flush=True)
    args.output.write_text(json.dumps({'counts':results,'retrieval':reports},ensure_ascii=False))


if __name__=='__main__':
    run()
