"""Read retrieved passages using a local GGUF model over a Unix socket."""
import argparse
from datetime import date
import http.client
import json
from pathlib import Path
import re
import socket
import sys
import time
import numpy as np
import pandas as pd

from compare import read

here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import submission

parser=argparse.ArgumentParser()
parser.add_argument('--socket',required=True)
parser.add_argument('--mode',choices=['facts','reason','expanded','decision','strict'],default='facts')
parser.add_argument('--test-only',action='store_true')
args=parser.parse_args()
stem='reader4-'+args.mode

from local_gguf import chat

train,test=[read(data/f'{part}.csv') for part in ('train','test')]
questions=pd.concat([train,test])
if args.mode=='strict':
    retrieval_file=here/'strict-symbolic'
elif args.mode in ('expanded','decision'):
    retrieval_file=here/'expanded-support'
else:
    retrieval_file=here.parent/'arithmetic-dense'
retrieved=pd.concat([read(retrieval_file.parent/(retrieval_file.name+s+'.csv')) for s in ([''] if args.test_only else ['-oof',''])])
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
if args.mode=='strict':
    hints=json.loads((here/'strict-hints.json').read_text())
elif args.mode!='facts':
    hints=json.loads((here/'arithmetic-hints.json').read_text())
else:
    hints={}
def prior(stem):
    return pd.concat([read(here/(stem+s+'.csv')) for s in ('-oof','')])
alternatives=[]
if args.mode=='decision':
    alternatives=[prior(s) for s in ('reader4-facts','reader4-facts-calc','reader4-reason','reader4-expanded','grounded')]

out=here/(stem+'.jsonl')
done={r['qid'] for r in map(json.loads,out.read_text().splitlines())} if out.exists() else set()

def snippet(text,question):
    if len(text)<=1800: return text
    parts=re.split(r'(?<=[.!?])\s+|\n+',text)
    def terms(s): return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
    q=terms(question)
    scores=[len(terms(s)&q) for s in parts]
    selected=set(np.argsort(-np.array(scores),kind='stable')[:5])
    selected.add(0)
    return ' '.join(parts[k] for k in sorted(selected))[:2000]

formats={'number':'число без единиц', 'date':'дату YYYY-MM-DD','choice':'букву a, b, c или d',
         'yesno':'yes или no','status':'done, promised, postponed или cancelled'}

def calculate(calc):
    tokens=calc.strip().lower().replace(',','.').split()
    if len(tokens)!=3: return None
    op,left,right=tokens
    if op in ('days','months','years'):
        a,b=sorted([date.fromisoformat(left),date.fromisoformat(right)])
        months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
        return str({'days':(b-a).days,'months':months,'years':months//12}[op])
    a,b=float(left),float(right)
    if op=='diff': value=abs(a-b)
    elif op=='sum': value=a+b
    elif op=='ratio': value=a/b
    elif op=='percent': value=100*a/b
    else: return None
    return format(value,'.9g') if np.isfinite(value) else None

def schema(fmt):
    answer={'type':'string'}
    vocab={'choice':list('abcd'),'yesno':['yes','no'],'status':['done','postponed','cancelled']}
    if fmt in vocab: answer['enum']=vocab[fmt]+['promised','no_info']
    fields={}
    if args.mode=='facts': fields['fact']={'type':'string'}
    if fmt=='number' and args.mode=='facts': fields['calc']={'type':'string'}
    fields['answer']=answer
    fields['sources']={'type':'array','items':{'type':'integer','minimum':1,'maximum':5},'maxItems':5}
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}

system=('Ответь по городскому архиву на дату вопроса. Сначала установи объект и момент, '
        'о которых спрашивают. Позднейшие планы в посте не подтверждают выполнения. '
        'Если спрашивают, исполнилось ли обещание, а в архиве есть только обещание, '
        'допустим promised. Если информации нет, допустим no_info. '
        'В источниках укажи номера отрывков, которые подтверждают ответ, начиная с наиболее важного. ')
def predict(i):
    r=questions.iloc[i]
    qid=questions.index[i]
    base=retrieved.loc[qid]
    ids=base.evidence.split()
    suggestions=[]
    if alternatives:
        suggestions=list(dict.fromkeys(frame.at[qid,'answer'] for frame in alternatives))
        np.random.default_rng(42+int(i)).shuffle(suggestions)
        votes={}
        for ranking in [ids,*[f.at[qid,'evidence'].split() for f in alternatives[:4]]]:
            for rank,pid in enumerate(ranking):
                votes[pid]=votes.get(pid,0)+1/(2+rank)
        ids=sorted(votes,key=votes.get,reverse=True)[:5]
        if len(suggestions)==1:
            record=dict(qid=qid,answer=suggestions[0],computed=suggestions[0],evidence=' '.join(ids),parsed=True)
            return record
    posts=[]
    for k,j in enumerate(ids,1):
        p=cor.loc[int(j)]
        assert str(p.date)<=r.asked_at
        posts.append(f'[{k}] {p.date} | {snippet(p.text,r.question)}')
    desc=system
    if args.mode=='facts':
        desc+='В поле fact запиши опорные факты в одной фразе до 15 слов. '
        if r.answer_format=='number':
            desc+=('Если требуется расчёт, в calc запиши операцию и два операнда через пробел. '
                   'days, months, years принимают две даты YYYY-MM-DD и дают расстояние между ними. '
                   'diff, sum, ratio, percent принимают два числа в нужных единицах. '
                   'Если число названо прямо, оставь calc пустым. ')
    user='\n\n'.join(posts)+f'\n\nНа {r.asked_at}. {r.question}\n{r.options}\nУкажи {formats[r.answer_format]}. Единица: {r.unit}.'
    if qid in hints:
        user+='\nВозможные вычисления, автоматически извлечённые из архива. Проверь, относятся ли исходные факты именно к вопросу. Можно дать другой ответ.\n'+'\n'.join(hints[qid])
    if suggestions:
        user+='\nДругие чтения тех же постов дали варианты: '+', '.join(suggestions)+'. Проверь объект, дату и единицы по постам. Выбери подтверждённый вариант или запиши свой.'
    payload=dict(messages=[dict(role='system',content=desc),dict(role='user',content=user)],
                 temperature=0,seed=42,max_tokens=260 if args.mode!='facts' else 150,
                 chat_template_kwargs={'enable_thinking':args.mode!='facts'},
                 response_format={'type':'json_schema','json_schema':{'name':'prediction','strict':True,'schema':schema(r.answer_format)}})
    raw=chat(args.socket,payload)
    try: obj=json.loads(raw)
    except ValueError: obj={}
    answer=str(obj.get('answer','')).lower().strip()
    if r.answer_format=='number': answer=answer.replace(',','.')
    if not submission.valid_answer(answer,r.answer_format): answer=base.answer
    calc=None
    if r.answer_format=='number':
        try: calc=calculate(str(obj.get('calc','')))
        except (ValueError,ZeroDivisionError,OverflowError): pass
    chosen=[ids[k-1] for k in obj.get('sources',[]) if isinstance(k,int) and 1<=k<=len(ids)]
    evidence=' '.join(dict.fromkeys(chosen+ids))
    record=dict(qid=qid,answer=answer,computed=calc or answer,evidence=evidence,parsed='answer' in obj)
    return record

from concurrent.futures import ThreadPoolExecutor
indices=np.arange(len(train) if args.test_only else 0,len(questions))
pending=[i for i in np.random.default_rng(42).permutation(indices) if questions.index[i] not in done]
with ThreadPoolExecutor(max_workers=2) as workers, out.open('a') as stream:
    for record in workers.map(predict,pending):
        stream.write(json.dumps(record,ensure_ascii=False)+'\n')
        stream.flush()
        done.add(record['qid'])
        if len(done)%25==0: print('completed',len(done),flush=True)

frame=pd.read_json(out,lines=True,dtype=False).set_index('qid')
assert frame.index.is_unique
for subset,s in [(train,'-oof'),(test,'')]:
    if args.test_only and s:
        continue
    pred=frame.loc[subset.index,['answer','evidence']].copy()
    pred.to_csv(here/(stem+s+'.csv'))
    pred.answer=frame.loc[subset.index,'computed']
    pred.to_csv(here/(stem+'-calc'+s+'.csv'))
