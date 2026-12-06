"""Run a quantized archive reader with llama.cpp offline; output only selected evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import score,submission
arg=argparse.ArgumentParser()
arg.add_argument('--split',required=True,choices=['train','test'])
arg.add_argument('--limit',type=int)
arg.add_argument('--binary',type=Path,required=True)
arg.add_argument('--weights',type=Path,required=True)
arg.add_argument('--retrieval',default='hybrid')
arg.add_argument('--prefix',default='native4')
arg.add_argument('--gpu-layers',default='99')
args=arg.parse_args()
tr,te=[pd.read_csv(root/'data'/f'{p}.csv',dtype=str,keep_default_na=False) for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
ret=pd.concat([pd.read_csv(root/(args.retrieval+s),dtype=str,keep_default_na=False) for s in ['-oof.csv','.csv']]).set_index('qid').loc[qs.qid].reset_index()
cor=pd.read_parquet(root/'data/corpus.parquet')
idx=cor.set_index('post_id')
cand=np.load(root/'retrieval-candidates.npz')
indices=np.arange(len(tr)) if args.split=='train' else np.arange(len(tr),len(qs))
if args.limit and args.split=='train':
    groups=tr.merge(pd.read_csv(root/'data/train_groups.csv'),on='qid')['group']
    _,va=next(GroupKFold(4).split(tr,groups=groups))
    indices=pd.Series(va).sample(frac=1,random_state=42).to_numpy()[:args.limit]
elif args.limit:indices=indices[:args.limit]
out=root/f'{args.prefix}-{args.split}.csv'
done=set(pd.read_csv(out,dtype=str).qid) if out.exists() else set()
def stems(text):return {w[:5] for w in re.findall(r'\w{3,}',text.lower())}
def snippet(text,q):
    if len(text)<1100:return text
    parts=re.split(r'(?<=[.!?])\s+|\n+',text)
    words=stems(q)
    ix=sorted(sorted(range(len(parts)),key=lambda i:len(stems(parts[i])&words),reverse=True)[:5])
    return ' '.join(parts[i] for i in ix)[:1250]
formats={'number':'десятичное число без единиц','date':'дата YYYY-MM-DD','yesno':'yes либо no','choice':'буква a, b, c или d','status':'done (сделано), promised (только план), postponed (перенесено), cancelled (отменено)'}
def prepare(i):
    r=qs.iloc[i];ids=list(map(int,ret.evidence.iloc[i].split()))
    top=cand['idx'][i,np.argsort(-cand['ranking'][i])[:18]]
    extras=[int(cor.post_id.iloc[j]) for j in top if int(cor.post_id.iloc[j]) not in ids]
    seen=[stems(idx.loc[j,'text']) for j in ids]
    for _ in range(min(2,len(extras))):
        def quality(j):
            t=stems(idx.loc[j,'text'])
            return .45/(1+extras.index(j))+.55*(1-max(len(t&s)/max(1,len(t|s)) for s in seen))
        j=max(extras,key=quality);ids.append(j);seen.append(stems(idx.loc[j,'text']));extras.remove(j)
    posts=[]
    for k,j in enumerate(ids,1):
        post=idx.loc[j]
        assert str(post.date)<=r.asked_at
        posts.append(f'[{k}] {post.date} '+snippet(post.text,r.question))
    prompt=('Ответь по материалам городского архива на указанную дату. Проверь, о том ли объекте речь. '
            'Учитывай различие между обещанием и фактом, датой новости и датой события. '
            'Если спрашивают разность, срок или цену, рассчитай ответ в заданных единицах. '
            'Если событие только обещано, возможен promised. При отсутствии сведений возможен no_info. '
            'Верни JSON с полями answer и evidence. Evidence — номера подтверждающих фрагментов по убыванию важности.\n'
            +f'Дата вопроса {r.asked_at}. Вопрос: {r.question}\nФормат: {formats[r.answer_format]}. Единица: {r.unit}. Варианты: {r.options}.\n'
            +'\n'.join(posts))
    return ids,prompt
schema=json.dumps({'type':'object','properties':{'answer':{'type':'string'},'evidence':{'type':'array','items':{'type':'integer','minimum':1,'maximum':7},'maxItems':5}},'required':['answer','evidence'],'additionalProperties':False})
def infer(i):
    r=qs.iloc[i];ids,prompt=prepare(i)
    cmd=[str(args.binary),'-m',str(args.weights),'--offline','--no-warmup','--single-turn','--simple-io','--no-display-prompt','--color','off','--log-disable','--reasoning','off','--temp','0','--seed','42','--json-schema',schema,'-n','65','-c','4096','-ngl',args.gpu_layers,'-t','4','-p',prompt]
    env=dict(os.environ,LD_LIBRARY_PATH=str(args.binary.parent)+':'+os.environ.get('LD_LIBRARY_PATH',''))
    result=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=200)
    if result.returncode:raise RuntimeError(f'llama-cli exit {result.returncode}: '+result.stderr[-500:])
    for m in reversed(re.findall(r'\{[^{}]+\}',result.stdout)):
        try:o=json.loads(m)
        except ValueError:continue
        a=str(o.get('answer','')).strip().lower()
        if r.answer_format=='number':a=a.replace(',','.')
        if not submission.valid_answer(a,r.answer_format):continue
        ev=[ids[int(k)-1] for k in o.get('evidence',[]) if str(k).isdigit() and 1<=int(k)<=len(ids)]
        return a,' '.join(map(str,list(dict.fromkeys(ev+ids))[:5])),True
    return ret.answer.iloc[i],ret.evidence.iloc[i],False
valid=0
for k,i in enumerate(indices):
    qid=qs.qid.iloc[i]
    if qid in done:continue
    st=time.monotonic();answer,evidence,parsed=infer(i);valid+=int(parsed)
    first=not out.exists()
    with out.open('a',newline='') as f:
        wr=csv.writer(f)
        if first:wr.writerow(['qid','answer','evidence'])
        wr.writerow([qid,answer,evidence])
    if k%10==0:print(k,len(indices),'last seconds',round(time.monotonic()-st,2),'parsed',valid,flush=True)
if args.split=='train':
    pred=pd.read_csv(out,dtype=str,keep_default_na=False)
    p={r.qid:dict(answer=r.answer,evidence=r.evidence.split()) for r in pred.itertuples()}
    result=score.summarize([score.score_item(g,p[g['id']]) for g in score.load_gold([str(root/'data/train.csv')]) if g['id'] in p])
    print('Held out',len(p),result['S'],result['level'],flush=True)
