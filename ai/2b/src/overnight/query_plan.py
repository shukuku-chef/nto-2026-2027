import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from compare import read
from local_gguf import chat

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--socket',required=True)
args=parser.parse_args()
q=pd.concat([read(here/'data'/f'{p}.csv') for p in ('train','test')])
out=here/'query-plan.jsonl'
done={x['qid'] for x in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
instructions=('Подготовь поисковые запросы к архиву городских новостей для ответа на вопрос. '
              'Назови конкретные события, места, организации и действия из вопроса. '
              'Если надо сравнить два события, раздели их. Используй лексику, возможную в посте. '
              'Не угадывай даты, цены и названия. Дай от одного до трёх коротких поисковых запросов.')
schema={'type':'object','properties':{'queries':{'type':'array','items':{'type':'string'},'minItems':1,'maxItems':3}},
        'required':['queries'],'additionalProperties':False}
for r in q.itertuples():
    if r.Index in done: continue
    text=r.question+' '+r.options
    payload=dict(messages=[dict(role='system',content=instructions),dict(role='user',content=text)],
                 temperature=0,seed=42,max_tokens=160,chat_template_kwargs={'enable_thinking':False},
                 response_format={'type':'json_schema','json_schema':{'name':'plan','strict':True,'schema':schema}})
    raw=chat(args.socket,payload)
    try: parts=json.loads(raw)['queries']
    except (ValueError,KeyError): parts=[]
    pieces=[p[:230] for p in parts if isinstance(p,str) and len(p.split())>=2][:3]
    if not pieces: pieces=[r.question]
    with out.open('a') as f: f.write(json.dumps({'qid':r.Index,'queries':pieces},ensure_ascii=False)+'\n')
    done.add(r.Index)
    if len(done)%50==0: print('queries',len(done),flush=True)
