"""Fit a small neural verifier on pairs of dated publications."""
import argparse
from itertools import product
import json
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer

from compare import compare, read, score
from interval_pool import by_id, dates, duration, events, posts, questions, root, terms, train

groups = read(root/'data/train_groups.csv').loc[train.index,'group']
gold = {r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
base = read(root/'calendar-reader-oof.csv')
linked = json.loads((root/'linked-posts.json').read_text())
checked = json.loads((root/'program-targets-train.json').read_text())


def extract(text,query):
    parts = re.split(r'(?<=[.!?])\s+|\n+',text)
    key = set(terms(query))
    best = max(parts,key=lambda p:len(key & set(terms(p)))/(1+len(p)/350))
    if best == parts[0]:
        return best[:330]
    return parts[0][:80]+' '+best[:250]


def prepare(qid,pair,rank,with_target):
    q=questions.loc[qid]
    hints = events(q.question)
    a,b = [by_id.get_loc(int(p)) for p in pair]
    assert dates[b] <= np.datetime64(q.asked_at)
    dt = [pd.Timestamp(dates[j]) for j in (a,b)]
    value = str(duration(*dt,q.unit))
    prefix = f'{q.asked_at}. {q.question}'
    excerpts = [f'{t.date()}: {extract(posts.text.iat[j],h)}'
                for t,j,h in zip(dt,(a,b),hints)]
    current = base.at[qid,'evidence'].split()
    refs = list(dict.fromkeys([*pair,*current]))[:5]
    outcome=score.score_item(gold[qid],{'answer':value,'evidence':refs})['s'] if with_target else None
    return (prefix,' [SEP] '.join(excerpts),value,refs,rank,outcome)


def build(qid,roles,fit):
    q = train.loc[qid]
    ranked = [sorted(d,key=d.get,reverse=True) for d in roles]
    pools = [list(dict.fromkeys([*ranked[k][:7],*map(str,linked[qid][k][:5])]))
             for k in range(2)]
    ref = base.at[qid,'evidence'].split()
    pairs = []
    for p,r in product(*pools):
        i,j=by_id.get_indexer([int(p),int(r)])
        if dates[i]<dates[j]<=np.datetime64(q.asked_at):
            left = ranked[0].index(p) if p in ranked[0] else 35
            right = ranked[1].index(r) if r in ranked[1] else 35
            prior = .55/(1+left)+.55/(1+right)+.18*(int(p in ref)+int(r in ref))
            pairs.append(((p,r),prior))
    pairs.sort(key=lambda t:-t[1])
    out = [prepare(qid,p,s,fit) for p,s in pairs[:70]]
    if fit:
        added = list(dict.fromkeys(tuple(map(str,t['posts'])) for t in checked.get(qid,[])
                                  if t.get('report_dates')))
        out.extend(prepare(qid,p,.55,True) for p in added[:4])
    return out


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,default=0,choices=range(4))
    args=parser.parse_args()
    fit,held=list(GroupKFold(4).split(train,groups=groups))[args.fold]
    assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
    seed=1181+args.fold
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.42)
    rng=np.random.default_rng(seed)
    lines=(root/f'checks/event-token-roles-nested-{args.fold}.jsonl').read_text().splitlines()
    roles={r['qid']:r['scores'] for r in map(json.loads,lines)}
    train_cases={qid:build(qid,roles[qid],True) for qid in train.index[fit] if qid in roles}
    fit_pairs=[]
    for qid,items in train_cases.items():
        good=[v for v in items if v[-1]>.40]
        bad=[v for v in items if v[-1]<=0.]
        if good and bad:
            for _ in range(16):
                p = good[int(rng.integers(len(good)))]
                n = bad[int(rng.integers(len(bad)))]
                fit_pairs.append((p,n,np.sqrt(gold[qid]['_w'])))
    print(len(fit_pairs),'training contrasts',flush=True)
    path=root/'qa-models/tiny'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).cuda()
    head=nn.Linear(model.config.hidden_size,1).cuda()
    parameters=[*model.parameters(),*head.parameters()]
    optimizer=torch.optim.AdamW(parameters,lr=3e-5,weight_decay=.025)

    def batch(rows):
        vec=tok([r[0] for r in rows],[r[1] for r in rows],max_length=310,padding=True,
                truncation='only_second',return_tensors='pt').to('cuda')
        return head(model(**vec).last_hidden_state[:,0]).flatten()

    start=time.monotonic()
    for epoch in range(3):
        model.train()
        head.train()
        perm=rng.permutation(len(fit_pairs))
        loss_total=[]
        for i in range(0,len(perm),10):
            chosen=[fit_pairs[j] for j in perm[i:i+10]]
            prediction=batch([row for a,b,_ in chosen for row in (a,b)])
            weight=torch.tensor([w for _,_,w in chosen],device='cuda',dtype=torch.float32)
            loss=(torch.nn.functional.softplus(prediction[1::2]-prediction[::2])*weight).sum()/weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            optimizer.step()
            loss_total.append(float(loss.detach()))
        print('epoch',epoch+1,round(float(np.mean(loss_total)),4),
              'seconds',int(time.monotonic()-start),flush=True)

    model.eval()
    head.eval()
    before=base.loc[[q for q in train.index[held] if q in roles]]
    out=before.copy()
    with torch.inference_mode():
        for qid in before.index:
            items=build(qid,roles[qid],False)
            chunks=[batch(items[i:i+30]).cpu().numpy() for i in range(0,len(items),30)]
            if not chunks:
                continue
            raw=np.concatenate(chunks)
            fit_score=raw+.85*np.array([r[-2] for r in items])
            j=int(fit_score.argmax())
            existing=before.at[qid,'answer']
            value=score.norm(existing,'number')[0]
            old=[float(fit_score[k]) for k,r in enumerate(items)
                 if score.correct(float(r[2]),value,'number')]
            if old and fit_score[j] < max(old)+.55:
                continue
            if not old and raw[j]-np.median(raw)<.9:
                continue
            _,_,answer,evidence,*_=items[j]
            out.loc[qid]=[answer,' '.join(evidence)]
    l=root/'checks'/f'duration-pair-pilot-{args.fold}-base.csv'
    r=root/'checks'/f'duration-pair-pilot-{args.fold}.csv'
    before.to_csv(l)
    out.to_csv(r)
    print('Changed',int(out.answer.ne(before.answer).sum()),'of',len(out),flush=True)
    compare(l,r)


if __name__ == '__main__':
    run()
