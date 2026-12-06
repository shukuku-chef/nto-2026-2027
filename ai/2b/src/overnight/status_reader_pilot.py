"""Classify time-sensitive status and yes/no questions from cited posts."""
import argparse
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer

from compare import compare, read, score
from interval_pool import root, train, test, questions

groups=read(root/'data/train_groups.csv').loc[train.index,'group']
posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
names=('calendar-reader','cloud-restricted4','cloud-restricted4-v1',
       'cloud-restricted4-v2','passage-support','status-timeline')
readers=[pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]) for name in names]
base=readers[0]
labels=('yes','no','done','promised','postponed','cancelled','no_info')
allowed={'yesno':(0,1,3,6),'status':(2,3,4,5,6)}
cue=re.compile(r'заработ|план|прош[её]л|отмен|сдвин|перен[её]с|законч|состоял|начн|будет|сегодня|пока')


def terms(text):
    return {t[:5] for t in re.findall(r'[а-яa-z0-9]{3,}',text.lower().replace('ё','е'))}


def excerpt(q,p):
    d=posts.loc[int(p)]
    assert str(d.date)<=q.asked_at
    story=terms(q.question)
    segments=re.split(r'(?<=[.!?])\s+|\n+',d.text)
    top=max(segments,key=lambda s:(len(story&terms(s))+.6*bool(cue.search(s.lower())))/
                                       (1+len(s)/330))
    text=top[:180] if top==segments[0] else segments[0][:70]+' '+top[:105]
    return f'{d.date}: {text}'


def pack(qid,ids):
    q=questions.loc[qid]
    ids=sorted(ids,key=lambda p:posts.at[int(p),'date'])
    document=' [SEP] '.join(excerpt(q,p) for p in ids)
    return q.answer_format, f'{q.asked_at}. {q.question}', document


def inputs(qid):
    variants=[r.at[qid,'evidence'].split() for r in readers]
    mixed=list(dict.fromkeys([p for k in range(3) for ls in variants for p in ls[k:k+1]]))
    return variants[0][:4],mixed[:4]


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,default=0,choices=range(5))
    args=parser.parse_args()
    if args.fold<4:
        fit,held=list(GroupKFold(4).split(train,groups=groups))[args.fold]
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
    else:
        fit,held=np.arange(len(train)),np.arange(len(train),len(questions))
    seed=2971+args.fold
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.42)
    source=root/'qa-models/tiny'
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model=AutoModel.from_pretrained(source,local_files_only=True,add_pooling_layer=False).cuda()
    head=nn.Sequential(nn.Dropout(.13),nn.Linear(model.config.hidden_size,len(labels))).cuda()
    parameters=[*model.parameters(),*head.parameters()]
    optimizer=torch.optim.AdamW(parameters,lr=3e-5,weight_decay=.025)
    train_cases=[]
    for qid in train.index[fit]:
        r=train.loc[qid]
        if r.answer_format not in allowed:
            continue
        ix=labels.index(r.answer)
        annotated=[p for p in r.evidence.split() if str(posts.at[int(p),'date'])<=r.asked_at]
        old,mixed=inputs(qid)
        for variant in (old,mixed,list(dict.fromkeys([*annotated[:2],*mixed]))[:4]):
            if not set(variant)&set(annotated) and r.answer!='no_info':
                continue
            train_cases.append((*pack(qid,variant),ix))
    print(len(train_cases),'training readings',flush=True)

    def logits(rows):
        x=tok([r[1] for r in rows],[r[2] for r in rows],max_length=296,
              padding=True,truncation='only_second',return_tensors='pt').to('cuda')
        y=head(model(**x).last_hidden_state[:,0])
        mask=torch.tensor([[i in allowed[r[0]] for i in range(len(labels))] for r in rows],device='cuda')
        return torch.where(mask,y,-torch.inf)

    start=time.monotonic()
    for epoch in range(5):
        model.train()
        head.train()
        order=rng.permutation(len(train_cases))
        total=[]
        for j in range(0,len(order),16):
            batch=[train_cases[i] for i in order[j:j+16]]
            target=torch.tensor([r[3] for r in batch],device='cuda')
            raw=logits(batch)
            loss=torch.nn.functional.cross_entropy(raw,target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1)
            optimizer.step()
            total.append(float(loss.detach()))
        print('epoch',epoch+1,round(float(np.mean(total)),4),'seconds',round(time.monotonic()-start),flush=True)

    model.eval()
    head.eval()
    chosen=[q for q in questions.index[held] if questions.at[q,'answer_format'] in allowed]
    old=base.loc[chosen]
    out=old.copy()
    with torch.inference_mode():
        for qid in chosen:
            cited,mixed=inputs(qid)
            views=[pack(qid,p) for p in (cited,mixed)]
            avg=logits(views).softmax(-1).mean(0).cpu().numpy()
            j=int(avg.argmax())
            before=labels.index(old.at[qid,'answer']) if old.at[qid,'answer'] in labels else 6
            votes=sum(r.at[qid,'answer']==labels[j] for r in readers[1:])
            if votes>=1 and avg[j]>=.61 and avg[j]-avg[before]>.39:
                out.at[qid,'answer']=labels[j]
                if labels[j]=='no_info':
                    out.at[qid,'evidence']=''
    l=root/'checks'/f'status-reader-base-{args.fold}.csv'
    r=root/'checks'/f'status-reader-pilot-{args.fold}.csv'
    old.to_csv(l)
    out.to_csv(r)
    print(int(out.answer.ne(old.answer).sum()),'answer changes',flush=True)
    if args.fold<4:
        compare(l,r)


if __name__ == '__main__':
    run()
