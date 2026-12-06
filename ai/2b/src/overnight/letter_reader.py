"""Score Russian answer descriptions in two shuffled orders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from compare import read
from local_gguf import LocalConnection

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--socket',required=True)
args=parser.parse_args()
data=root/'data'
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
gold_groups=read(data/'train_groups.csv').loc[train.index,'group'].values
options=json.loads((root/'strict-hints.json').read_text())
strict=pd.concat([read(root/('strict-symbolic'+s+'.csv')) for s in ('-oof','')]).loc[q.index]
archive=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')[:len(q)]
similarity=vectors@vectors[:len(train)].T
folds=list(GroupKFold(4).split(train,groups=gold_groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
lookup={i:fit for fit,held in folds for i in held}
symbols='ABCDEFGHIJKLMNO'
translations={'yes':'да','no':'нет','done':'состоялось или выполнено','promised':'обещание или план без подтверждения исполнения',
              'postponed':'срок перенесён','cancelled':'отменено','no_info':'в архиве нет сведений'}
def api(endpoint,payload):
    conn=LocalConnection('local')
    conn.path=args.socket
    try:
        conn.request('POST',endpoint,json.dumps(payload).encode(),{'Content-Type':'application/json'})
        response=conn.getresponse()
        result=json.loads(response.read())
        if response.status!=200:raise RuntimeError(response.status,str(result.get('error',{}))[:200])
        return result
    finally:
        conn.close()
codes=[api('/tokenize',{'content':s,'add_special':False})['tokens'] for s in symbols]
assert all(len(c)==1 for c in codes)
def describe(row,a):
    if row.answer_format=='choice' and a in list('abcd'):
        ix=ord(a)-ord('a')
        opts=json.loads(row.options)
        return opts[ix][2:] if ix<len(opts) else a
    return translations.get(a,a+' '+row.unit if row.unit else a)
def predict(i):
    row=q.iloc[i]
    fmt=row.answer_format
    choices={'choice':list('abcd'),'yesno':['yes','no'],'status':['done','postponed','cancelled']}.get(fmt,[])
    opts=list(dict.fromkeys([*choices,*options.get(q.index[i],[]),strict.answer.iat[i],'promised','no_info']))
    ids=strict.evidence.iat[i].split()
    if not ids:
        return {'qid':q.index[i],'answer':'no_info','evidence':'','values':opts,'logits':[0.]*len(opts)}
    fit=lookup[i]
    same=fit[train.answer_format.iloc[fit].values==fmt]
    sim=similarity[i,same]+.1*((train.unit.iloc[same].values==row.unit)&bool(row.unit))
    seen=set()
    examples=[]
    for j in same[np.argsort(-sim,kind='stable')]:
        if gold_groups[j] in seen:continue
        seen.add(gold_groups[j])
        sample=train.iloc[j]
        examples.append(sample.question+' Ответ: '+describe(sample,sample.answer))
        if len(examples)==2:break
    doc=[]
    for j in ids:
        p=archive.loc[int(j)]
        assert str(p.date)<=row.asked_at
        doc.append(str(p.date)+' '+p.text[:1350])
    problem='\n'.join(examples)+'\n\n'+row.question+'\nДата вопроса '+row.asked_at+'. '+row.unit+'\n\n'+'\n\n'.join(doc)
    logits=np.zeros(len(opts))
    order=np.random.default_rng(42+int(i)).permutation(len(opts))
    for perm in [order,order[::-1]]:
        menu='\n'.join(symbols[k]+'. '+describe(row,opts[j]) for k,j in enumerate(perm))
        user=problem+'\n\n'+row.question+'\n'+menu+'\nЗапиши букву правильного ответа.'
        n=len(opts)
        payload=dict(messages=[{'role':'system','content':'Прочитай архив на указанную дату. Примеры в начале показывают, как понимать разные вопросы. Для нового вопроса выбери вариант, подтверждённый архивом.'},
                              {'role':'user','content':user}],chat_template_kwargs={'enable_thinking':False},
                     grammar=f'root ::= [{symbols[:n]}]',temperature=0,seed=42,max_tokens=1,logprobs=True,
                     top_logprobs=20,logit_bias={str(code[0]):18 for code in codes[:n]})
        reply=api('/v1/chat/completions',payload)['choices'][0]['logprobs']['content'][0]['top_logprobs']
        v={r['token']:r['logprob'] for r in reply}
        prob=np.array([v.get(s,-30.) for s in symbols[:n]])
        logits[perm]+=(prob-prob.mean())/2
    return {'qid':q.index[i],'answer':opts[logits.argmax()],'evidence':' '.join(ids),'values':opts,'logits':logits.tolist()}

out=root/'letter-reader.jsonl'
done={r['qid'] for r in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
todo=[i for i in np.random.default_rng(42).permutation(len(q)) if q.index[i] not in done]
with ThreadPoolExecutor(2) as pool,out.open('a') as f:
    for r in pool.map(predict,todo):
        f.write(json.dumps(r)+'\n')
        f.flush()
        done.add(r['qid'])
        if len(done)%50==0:print(len(done),flush=True)
rows=pd.read_json(out,lines=True,dtype=False).set_index('qid')
assert rows.index.is_unique and set(rows.index)==set(q.index)
for part,s in [(train,'-oof'),(test,'')]:rows.loc[part.index,['answer','evidence']].to_csv(root/f'letter-reader{s}.csv')
