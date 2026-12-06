"""Blind, order-balanced comparison of two numeric answers on distinct stories."""
import os,json,hashlib,tarfile,sys
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
src=Path('/kaggle/input');dst=Path('/kaggle/working');work=Path('/kaggle/temp/judge');work.mkdir(exist_ok=True,parents=True)
root=next(src.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(src.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data),str(root/'kaggle/program-four'),str(next(src.rglob('cpu_moe.py')).parent)]
import cpu_moe,score
from calculate import snippets
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train=read(data/'train.csv').drop(columns=['answer','evidence','level'])
groups=read(data/'train_groups.csv').group
old=read(next(src.rglob('yesno-routed-merged-oof.csv')))
posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
opts=json.loads((root/'checks/numeric-choice-event-candidates.json').read_text())
packets=[]
seen=set()
for k in train.sample(frac=1,random_state=20261203).index:
    row=train.loc[k];base=old.loc[k];group=groups.at[k]
    if row.answer_format!='number' or group in seen:continue
    def equal(a,b):return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')
    alt=next((v for v in opts.get(k,[]) if v['answer'] not in score.SPECIAL and not equal(v['answer'],base.answer) and v.get('evidence')),None)
    if not alt:continue
    refs=list(map(int,base.evidence.split()));other=list(dict.fromkeys([*(alt.get('pair') or []),*alt['evidence']]))
    ids=sorted(set(refs[:3]+other[:3]),key=lambda p:(str(posts.at[p,'date']),p))
    lines,_=snippets(row,ids,posts)
    prefix='\n'.join([f'{row.asked_at}. {row.question}',f'Единица измерения: {row.unit}',*lines])
    packets.append((k,base.answer,alt['answer'],refs,other[:5],prefix))
    seen.add(group)
    if len(packets)==48:break
assert len(packets)==48
model,binary,libs=cpu_moe.prepare(work,'q4')
uri='http://127.0.0.1:18742'
def api(route,kw):
    req=Request(uri+route,data=json.dumps(kw,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=600) as r:return json.load(r)
cmd=[str(binary),'-m',str(model),'--host','127.0.0.1','--port','18742','-ngl','0','-np','1','-c','4096','-b','256','-ub','128','-t',str(min(4,len(os.sched_getaffinity(0)))),'--offline','--no-webui']
env=dict(os.environ,LD_LIBRARY_PATH=libs,GGML_BACKEND_PATH=str(binary.parent))
records=[]
with cpu_moe.serve(cmd,env,work/'server.log',uri):
    tokens=[api('/tokenize',dict(content=c,add_special=False))['tokens'] for c in ('A','B')]
    assert all(len(t)==1 for t in tokens)
    tokens=[t[0] for t in tokens]
    for k,base,alt,refs,other,prefix in packets:
        probabilities=[]
        for a,b in [(base,alt),(alt,base)]:
            prompt=('<|im_start|>system\nВыбери более обоснованный ответ по датированным публикациям. Проверь величины, единицы и сроки. Верни одну букву A или B.<|im_end|>\n<|im_start|>user\n'
                    +prefix+f'\nA: {a}\nB: {b}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
            res=api('/completion',dict(prompt=prompt,n_predict=1,n_probs=2,temperature=1,min_p=0,top_k=0,top_p=1,post_sampling_probs=True,cache_prompt=True,logit_bias=[[t,100.] for t in tokens]))
            pr={t['id']:t['prob'] for t in res['completion_probabilities'][0]['top_probs']}
            assert sum(pr.get(t,0) for t in tokens)>.995
            probabilities.append(pr.get(tokens[1],0))
        pick=probabilities[0]>.7 and probabilities[1]<.3
        records.append(dict(qid=k,alt_probability=[probabilities[0],1-probabilities[1]],pick=pick))
        (dst/'pair-judge-records.json').write_text(json.dumps(records))
        if len(records)%8==0:print('Completed',len(records),'of',len(packets),flush=True)
gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
def row(k,a,e):return score.score_item(gold[k],dict(answer=a,evidence=e))
before=[];after=[];oracle=[]
for (k,b,a,refs,other,_),r in zip(packets,records):
    x,y=row(k,b,refs),row(k,a,other)
    before.append(x);after.append(y if r['pick'] else x);oracle.append(max([x,y],key=lambda t:t['s']))
w=np.array([v['w'] for v in before]);d=np.array([b['s']-a['s'] for a,b in zip(before,after)])
boot=np.random.default_rng(42).integers(len(w),size=(4000,len(w)))
rep=dict(n=len(w),base=score.total(before),judged=score.total(after),oracle=score.total(oracle),picked=sum(r['pick'] for r in records),ci=(100*np.quantile((w*d)[boot].sum(1)/w[boot].sum(1),[.025,.975])).tolist())
(dst/'pair-judge-metrics.json').write_text(json.dumps(rep,indent=2))
