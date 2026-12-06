"""Read fixed, dated search results. This stage never loads answers or evidence labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import re
import sys
import numpy as np
import pandas as pd
from local_gguf import LocalConnection
from quantities import candidates,temporal_unit
from compare import read

root=Path(__file__).resolve().parent
data=root/'data'
sys.path.insert(0,str(data))
import submission
qcols=['question','asked_at','answer_format','unit','options']
q=pd.concat([read(data/f'{part}.csv')[qcols] for part in ('train','test')])
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
cache=np.load(root/'timeline-features.npz')
offset,x,ids=[cache[k] for k in ('offsets','x','ids')]
words=lambda s:{w[:5] for w in re.findall(r'\w{3,}',s.lower())}
translations={'no_info':'в публикациях нет информации','promised':'это пока только обещание или план',
              'done':'фактически выполнено','postponed':'перенесено','cancelled':'отменено','yes':'да','no':'нет'}
alphabet='ABCDEFGHIJKLMNOPQRST'
def request(path,endpoint,body):
    c=LocalConnection('local')
    c.path=path
    try:
        c.request('POST',endpoint,json.dumps(body).encode(),{'Content-Type':'application/json'})
        r=c.getresponse()
        value=json.loads(r.read())
        if r.status!=200:raise RuntimeError('llama-server',r.status,str(value.get('error'))[:150])
        return value
    finally:c.close()

def shortlist(i):
    sl=slice(offset[i],offset[i+1])
    raw=x[sl]
    if not len(raw):return []
    # Combine two independent retrieval scores. Keep one slot for an older related post.
    order=np.argsort(-(.67*raw[:,8]+.33*raw[:,9]),kind='stable')
    sel=list(order[:5])
    for key in (0,1):
        for j in np.argsort(-raw[:,key],kind='stable'):
            if j not in sel:
                sel.append(j)
                break
    return ids[sl][sel].tolist()

def passages(row,pids):
    result=[]
    for pid in pids:
        doc=cor.loc[pid]
        assert str(doc.date)<=row.asked_at
        result.append((doc.text,pd.Timestamp(doc.date).date()))
    return result

def menu(row,posts):
    fmt=row.answer_format
    if fmt in ('number','date'):
        keys,feats=candidates(row,posts)
        quality=feats[:,0].copy()
        operation=feats[:,1].astype(int)
        if fmt=='number':
            t=row.question.lower()
            if temporal_unit(row.unit):desired=[8,9,10]
            elif 'во сколько' in t or 'раза' in t:desired=[13]
            elif 'на сколько' in t or 'разниц' in t:desired=[11]
            elif 'сумм' in t or 'всего' in t:desired=[6,7,12]
            elif '%' in row.unit:desired=[6,7,14,15]
            else:desired=[6,7]
            quality+=4*np.isin(operation,desired)
        select=np.argsort(-quality,kind='stable')[:10]
        opts=[keys[k] for k in select]
    else:
        opts={'choice':list('abcd'),'yesno':['yes','no'],'status':['done','postponed','cancelled']}[fmt].copy()
    return list(dict.fromkeys(opts+['promised','no_info']))

def display(row,value):
    if row.answer_format=='choice' and value in list('abcd'):
        opts=json.loads(row.options)
        return opts[ord(value)-97][2:] if len(opts)>ord(value)-97 else value
    return translations.get(value,value+' '+row.unit if row.unit else value)

def generate(i,path,codes):
    row=q.iloc[i]
    pids=shortlist(i)
    posts=passages(row,pids)
    opts=menu(row,posts)
    if not posts:return dict(qid=q.index[i],pids=[],direct='no_info',sources=[],options=opts,logits=[0.]*len(opts))
    context=[]
    context_words=words(row.question+' '+row.options)
    for k,(text,date) in enumerate(posts,1):
        if len(text)>900:
            parts=re.split(r'(?<=[.!?])\s+|\n+',text)
            take=sorted(range(len(parts)),key=lambda j:-len(words(parts[j])&context_words))[:3]
            text=' '.join(parts[j] for j in sorted(take))[:1000]
        context.append(f'[{k}] {date}. {text}')
    problem=row.question+'\n'+row.options+'\nДата '+row.asked_at+'. '+row.unit+'\n\n'+'\n\n'.join(context)
    def chat(user,**kwargs):
        body=dict(messages=[{'role':'user','content':user}],seed=42,temperature=0,chat_template_kwargs={'enable_thinking':False})
        return request(path,'/v1/chat/completions',dict(body,**kwargs))['choices'][0]
    fmt={'number':'число без единиц','date':'дату YYYY-MM-DD','yesno':'yes или no','choice':'a, b, c или d',
         'status':'done, promised, postponed или cancelled'}[row.answer_format]
    schema={'type':'object','properties':{'sources':{'type':'array','items':{'type':'integer','minimum':1,'maximum':len(posts)},'maxItems':4},
            'answer':{'type':'string'}},'required':['sources','answer'],'additionalProperties':False}
    raw=chat(problem+'\n\n'+row.question+'\nСначала укажи номера сообщений, подтверждающих ответ. Запиши '+fmt+
             '. Только обещание обозначай promised, отсутствие сведений no_info.',max_tokens=75,
             response_format={'type':'json_schema','json_schema':{'name':'reading','strict':True,'schema':schema}})['message']['content']
    try:obj=json.loads(raw)
    except ValueError:obj={}
    a=str(obj.get('answer','')).lower().strip()
    if row.answer_format=='number':a=a.replace(',','.')
    if not submission.valid_answer(a,row.answer_format):a=''
    if a and a not in opts:opts.append(a)
    refs=[pids[k-1] for k in obj.get('sources',[]) if isinstance(k,int) and 1<=k<=len(pids)]
    perm=np.random.default_rng(42+int(i)).permutation(len(opts))
    logits=np.zeros(len(opts))
    for ix in [perm,perm[::-1]]:
        choices='\n'.join(alphabet[k]+') '+display(row,opts[j]) for k,j in enumerate(ix))
        n=len(opts)
        reply=chat(problem+'\n\n'+row.question+'\n'+choices+'\nОтветь одной латинской буквой.',max_tokens=1,
                   grammar=f'root ::= [{alphabet[:n]}]',top_logprobs=20,logprobs=True,
                   logit_bias={str(code):18 for code in codes[:n]})
        v={r['token']:r['logprob'] for r in reply['logprobs']['content'][0]['top_logprobs']}
        p=np.array([v.get(s,-30.) for s in alphabet[:n]])
        logits[ix]+=(p-p.mean())/2
    return dict(qid=q.index[i],pids=pids,direct=a,sources=refs,options=opts,logits=logits.tolist())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--socket',required=True)
    args=parser.parse_args()
    codes=[request(args.socket,'/tokenize',dict(content=s,add_special=False))['tokens'] for s in alphabet]
    assert all(len(s)==1 for s in codes)
    out=root/'archive-views.jsonl'
    done={v['qid'] for v in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
    indices=[i for i in np.random.default_rng(42).permutation(len(q)) if q.index[i] not in done]
    with ThreadPoolExecutor(2) as pool,out.open('a') as f:
        for record in pool.map(lambda i:generate(i,args.socket,[s[0] for s in codes]),indices):
            f.write(json.dumps(record)+'\n')
            f.flush()
            done.add(record['qid'])
            if len(done)%50==0:print(len(done),flush=True)
