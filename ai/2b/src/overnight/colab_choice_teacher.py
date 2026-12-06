"""Score proposed answers against the cited passages using an offline teacher."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import string
import time

import pandas as pd
import torch

parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--weights',type=Path,required=True)
parser.add_argument('--options',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--limit',type=int,default=0)
args=parser.parse_args()
spec=importlib.util.spec_from_file_location('reason',args.data/'reason.py')
reason=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reason)
q=pd.read_csv(args.data/'train.csv',dtype=str,keep_default_na=False).set_index('qid')
corpus=pd.read_parquet(args.data/'corpus.parquet').set_index('post_id')
plan=json.loads((args.data/'reasoning-input.json').read_text())
options=json.loads(args.options.read_text())
assert 'answer' not in q.columns and set(options)==set(q.index)
model,tok,_=reason.load_teacher(args.weights)
labels=list(string.ascii_uppercase[:12])
label_tokens=[]
for a in labels:
    parts=[tok.encode(x,add_special_tokens=False) for x in (a,' '+a)]
    ids=sorted({x[0] for x in parts if len(x)==1})
    assert ids,a
    label_tokens.append(ids)

def title(a,row):
    if row.answer_format=='choice' and a in tuple('abcd'):
        opts=json.loads(row.options)
        return opts[ord(a)-97] if ord(a)-97<len(opts) else a
    return {'yes':'да','no':'нет','done':'состоялось','promised':'только запланировано',
            'postponed':'перенесено','cancelled':'отменено','no_info':'сведений нет','skip':'нет ответа'}.get(a,a)

def score_choices(row,ids,items,variant):
    ix=list(range(len(items)))
    seed=int.from_bytes(hashlib.sha256((row.question+row.asked_at).encode()).digest()[:8],'big')
    random.Random(seed+variant).shuffle(ix)
    refs={p:i for i,p in enumerate(ids,1)}
    excerpts=[]
    for p in ids:
        post=corpus.loc[p]
        assert str(post.date)<=row.asked_at
        excerpts.append(f'[{refs[p]}] {post.date}: {reason.snip(post.text,row.question,420)}')
    alternatives=[]
    for j,k in enumerate(ix):
        r=items[k]
        source=' '.join(str(refs[p]) for p in r['posts'][:3]) or '?'
        alternatives.append(f"{labels[j]}. {title(r['answer'],row)}. Посты {source}")
    content='\n'.join([f'На {row.asked_at}: {row.question}',f'Единица: {row.unit}',
        *excerpts,'Какой вариант подтверждается источниками? Запиши одну букву.',*alternatives])
    msg=[{'role':'user','content':content}]
    text=tok.apply_chat_template(msg,tokenize=False,enable_thinking=False,add_generation_prompt=True)+'Ответ:'
    inp=tok(text,add_special_tokens=False,return_tensors='pt').to('cuda')
    raw=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    lp=torch.stack([raw[t].logsumexp(0) for t in label_tokens[:len(items)]]).log_softmax(0).tolist()
    values=[0.]*len(items)
    for k,v in zip(ix,lp):
        values[k]=v
    return values

known={json.loads(s)['qid'] for s in args.output.read_text().splitlines()} if args.output.exists() else set()
todo=[r for r in plan if r['qid'] not in known]
if args.limit:
    todo=todo[:args.limit]
start=time.monotonic()
with torch.inference_mode(),args.output.open('a') as f:
    for i,rec in enumerate(todo,1):
        qid=rec['qid']
        row=q.loc[qid]
        items=options[qid]
        first=score_choices(row,rec['posts'],items,0)
        second=score_choices(row,rec['posts'],items,1)
        rank=sorted(range(len(items)),key=lambda j:first[j]+second[j],reverse=True)
        picked=items[rank[0]]
        evidence=' '.join(map(str,picked['posts']))
        item=dict(qid=qid,result=[picked['answer'],evidence,False],tokens=2,mode='choice',
                  margin=(first[rank[0]]+second[rank[0]]-first[rank[1]]-second[rank[1]])/2)
        f.write(json.dumps(item,ensure_ascii=False)+'\n')
        f.flush()
        if i%10==0 or i==len(todo):
            print(i,'/',len(todo),'seconds',round(time.monotonic()-start),flush=True)
