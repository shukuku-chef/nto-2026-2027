"""Rank an answer together with the passages that support it."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import read, score

root=Path(__file__).resolve().parent
data=root/'data'
sys.path.insert(0,str(data))
from submission import valid_answer

parser=argparse.ArgumentParser()
parser.add_argument('--encode',action='store_true')
parser.add_argument('--oracle',action='store_true')
parser.add_argument('--pairwise',action='store_true')
parser.add_argument('--export',type=Path)
parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
parser.add_argument('--output',default='joint-proof')
parser.add_argument('--limit',type=int,default=0,help='Limit inference for a smoke test')
args=parser.parse_args()
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
groups=read(data/'train_groups.csv').loc[train.index,'group']
posts=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
gold=score.load_gold([str(data/'train.csv')])
base='token-pair-reranked'
sources=[base,'utility-choice','cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2',
         'complete-answer-evidence','program','proof-reader','quantities','grounded-support']
tables=[pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]).loc[questions.index] for name in sources]
likelihood=json.loads((root/'complete-answer-scores.json').read_text())
intervals=[json.loads((root/f'{name}.json').read_text()) for name in ('interval-proposals','linked-intervals','duration-posterior')]
categories={'yesno':('yes','no'),'status':('done','promised','postponed','cancelled'),'choice':tuple('abcd')}
status={'yes':'да','no':'нет','done':'событие состоялось','promised':'событие ещё только планируется',
        'postponed':'событие перенесено','cancelled':'событие отменено',
        'no_info':'в источниках недостаточно сведений'}

def words(s):
    return {t[:5] for t in re.findall(r'[а-яa-z0-9]{3,}',s.lower().replace('ё','е'))}

def match(a,b,fmt):
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)

def excerpt(text,query):
    if len(text)<=350:
        return text
    parts=re.split(r'(?<=[.!?])\s+|\n+',text)
    line=max(parts,key=lambda p:len(words(p)&query)/(1+len(p)/350))
    return (parts[0][:80]+' '+line[:260]).strip() if line!=parts[0] else line[:350]

def build():
    raw=[]
    for i,r in enumerate(questions.itertuples()):
        fmt=r.answer_format
        guesses=[(t.answer.iat[i],t.evidence.iat[i].split()) for t in tables]
        old,evidence=guesses[0]
        all_docs=list(dict.fromkeys(d for _,ev in guesses for d in ev[:3]))
        if not all_docs:
            all_docs=evidence
        score_set=likelihood[r.Index]
        values=dict(zip(score_set['options'],score_set['logits']))
        extra=sorted(values,key=values.get,reverse=True)
        proof={}
        for interval in intervals:
            for a,(_,left,right) in interval.get(r.Index,{}).items():
                proof.setdefault(a,[str(left),str(right)])
        vals=list(dict.fromkeys([old,*categories.get(fmt,()),*(a for a,_ in guesses[:6]),*extra[:5],
                                 *(a for a,_ in guesses[6:]),*list(proof)[:6]]))
        vals=[a for a in vals if a!='skip' and valid_answer(a,fmt)][:12]
        if old=='skip':
            vals.insert(0,old)
        query=words(r.question)
        document=posts.loc[list(map(int,all_docs))] if all_docs else posts.iloc[:0]
        text={str(p):t for p,t in document.text.items()}
        supports={p:len(words(t)&query)/(1+len(t)/700) for p,t in text.items()}
        opts=json.loads(r.options) if fmt=='choice' else []
        for j,a in enumerate(vals):
            option=opts[ord(a)-97] if fmt=='choice' and a in 'abcd' and ord(a)-97<len(opts) else status.get(a,a)
            ballots=[match(a,b,fmt) for b,_ in guesses]
            matching=[p for k,b in enumerate(ballots) if b for p in guesses[k][1][:2]]
            selected=[] if a=='no_info' else list(dict.fromkeys([*proof.get(a,[]),*matching,*evidence,*all_docs]))[:5]
            if j==0:
                selected=evidence.copy()
            snippets=[]
            times=[]
            option_support=[]
            option_words=words(option)
            for pid in selected[:2]:
                d=posts.loc[int(pid)]
                assert str(d.date)<=r.asked_at
                times.append((pd.Timestamp(r.asked_at)-pd.Timestamp(d.date)).days)
                focus=excerpt(d.text,query|option_words)
                snippets.append(f"{d.date} {focus}")
                option_support.append(len(words(focus)&option_words)/max(1,len(option_words)))
            pscore=max((v for b,v in values.items() if match(a,b,fmt)),default=-24.)
            feats=[j==0,*ballots,sum(ballots),pscore,a in proof,len(selected),
                   float(np.log1p(min(times,default=1500))),
                   float(np.log1p(max(times,default=1500))),
                   sum(supports.get(d,0) for d in selected[:2]),max(option_support,default=0),
                   *[fmt==t for t in ('number','date','choice','status','yesno')]]
            sentence=f"{r.asked_at}. {r.question} Ответ: {option}. {r.unit}"
            raw.append((i,a,' '.join(selected),sentence,' / '.join(snippets),feats))
    return raw

options=build()
if args.export:
    import gzip
    with gzip.open(args.export,'wt',encoding='utf-8') as f:
        for record in options:
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print('Candidates',len(options))
    raise SystemExit(0)
if args.oracle:
    best=np.full(len(train),-.35)
    kept=np.zeros(len(train),dtype=bool)
    for i,a,ev,_,_,_ in options:
        if i>=len(train):
            break
        item=score.score_item(gold[i],{'answer':a,'evidence':ev.split()})
        best[i]=max(best[i],item['s'])
        kept[i]|=item['a']>0
    weights=[g['_w'] for g in gold]
    print('Answers with a correct candidate:',int(kept.sum()),'/',len(train))
    print('Oracle with the corresponding evidence lists:',100*np.average(best,weights=weights))
    raise SystemExit(0)
if args.limit:
    options=options[:args.limit]
key=hashlib.sha256(json.dumps(options,ensure_ascii=False).encode()).hexdigest()
cache=root/'checks'/('joint-proof-embeddings.npz' if not args.limit else f'joint-proof-smoke-{args.limit}.npz')

def encode():
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(2)
    folder=root.parent/'e5-fp16'
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    dtype=torch.float16 if args.device=='cuda' else torch.float32
    model=AutoModel.from_pretrained(folder,dtype=dtype,local_files_only=True).to(args.device).eval()
    result=np.empty((len(options),model.config.hidden_size),dtype='float16')
    order=np.argsort([len(a)+len(b) for _,_,_,a,b,_ in options],kind='stable')
    with torch.inference_mode():
        for start in range(0,len(order),24):
            idx=order[start:start+24]
            first=[options[k][3] for k in idx]
            second=[options[k][4] for k in idx]
            batch=tok(first,second,truncation=True,max_length=208,padding=True,return_tensors='pt').to(args.device)
            states=model(**batch).last_hidden_state.float()
            mask=batch.attention_mask[:,:,None]
            vec=(states*mask).sum(1)/mask.sum(1)
            result[idx]=torch.nn.functional.normalize(vec,dim=1).cpu().numpy()
            if start%(24*30)==0:
                print('Encoded',start+len(idx),'/',len(options),flush=True)
    t=cache.with_suffix('.tmp')
    with t.open('wb') as f:
        np.savez_compressed(f,key=key,values=result)
    t.replace(cache)

if args.encode and (not cache.exists() or str(np.load(cache)['key'])!=key):
    encode()
if args.limit:
    print('Smoke test:',np.load(cache)['values'].shape,flush=True)
    raise SystemExit(0)

with np.load(cache) as contents:
    assert str(contents['key'])==key
    raw=contents['values'].astype('float32')
owners=np.array([row[0] for row in options])
features=np.array([row[-1] for row in options],dtype='float32')
counts=np.bincount(owners,minlength=len(questions))
assert np.all(counts)
start=np.r_[0,np.cumsum(counts)]
base_rows=start[:-1]
assert [a for _,a,_,_,_,_ in (options[j] for j in base_rows)]==tables[0].answer.tolist()
assert [s for _,_,s,_,_,_ in (options[j] for j in base_rows)]==tables[0].evidence.tolist()

def outcome(row):
    i,a,ev,_,_,_=row
    return score.score_item(gold[i],{'answer':a,'evidence':ev.split()})['s'] if i<len(train) else 0.

truth=np.array([outcome(r) for r in options],dtype='float32')
y=truth-truth[base_rows[owners]]
delta=raw-raw[base_rows[owners]]
out=tables[0].copy()
splits=[*GroupKFold(4).split(train,groups=groups),
        (np.arange(len(train)),np.arange(len(train),len(questions)))]
for k,(fit,held) in enumerate(splits):
    learn=np.flatnonzero(np.isin(owners,fit) & (np.arange(len(options))!=base_rows[owners]))
    using=np.flatnonzero(np.isin(owners,held))
    weights=np.sqrt([gold[j]['_w'] for j in owners[learn]])/counts[owners[learn]]
    weights/=weights.mean()
    pca=PCA(n_components=40,svd_solver='randomized',random_state=42).fit(delta[learn])
    x=np.column_stack([features,pca.transform(delta)])
    scaler=StandardScaler().fit(x[learn])
    linear=Ridge(alpha=150).fit(scaler.transform(x[learn]),y[learn],sample_weight=weights)
    nonlinear=HistGradientBoostingRegressor(max_iter=130,max_leaf_nodes=9,min_samples_leaf=65,
        l2_regularization=7,random_state=42).fit(x[learn],y[learn],sample_weight=weights)
    gain=np.zeros(len(options))
    gain[using]=.5*linear.predict(scaler.transform(x[using]))+.5*nonlinear.predict(x[using])
    if args.pairwise:
        from catboost import CatBoostRanker,Pool
        rank_rows=np.flatnonzero(np.isin(owners,fit))
        rank_weight=np.sqrt([gold[j]['_w'] for j in owners[rank_rows]])
        ranker=CatBoostRanker(loss_function='PairLogit:max_pairs=90',iterations=240,depth=4,
            learning_rate=.055,l2_leaf_reg=12,random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
        ranker.fit(Pool(x[rank_rows],label=y[rank_rows],group_id=owners[rank_rows],group_weight=rank_weight))
        scores=np.zeros(len(options))
        scores[using]=ranker.predict(x[using])
        gain[using]=.60*gain[using]+.12*(scores[using]-scores[base_rows[owners[using]]])
        gain[base_rows]=0
    changed=0
    for i in held:
        values=gain[start[i]:start[i+1]]
        pick=int(np.argmax(values))
        if pick and values[pick]>.06:
            _,a,ev,_,_,_=options[start[i]+pick]
            out.iloc[i]=[a,ev]
            changed+=1
    print('Fold',k,'changed',changed,flush=True)
for table,suffix in [(train,'-oof'),(test,'')]:
    out.loc[table.index].to_csv(root/f'{args.output}{suffix}.csv')
