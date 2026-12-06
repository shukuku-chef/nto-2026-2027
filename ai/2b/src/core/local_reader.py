"""Use one local llama.cpp process per question; no network or external API."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--split',choices=['cv','test'],required=True)
parser.add_argument('--limit',type=int)
parser.add_argument('--binary',type=Path,required=True)
parser.add_argument('--weights',type=Path,required=True)
parser.add_argument('--threads',default='5')
args=parser.parse_args()
data=root/'data'
part='train' if args.split=='cv' else 'test'
qs=pd.read_csv(data/f'{part}.csv',dtype=str,keep_default_na=False)
retrieval=pd.read_csv(root/('evidence-oof.csv' if args.split=='cv' else 'evidence.csv'),dtype=str,keep_default_na=False)
qs=qs.merge(retrieval.rename(columns={'evidence':'retrieved','answer':'baseline'}),on='qid',validate='1:1')
if args.split=='cv':
    groups=qs.merge(pd.read_csv(data/'train_groups.csv'),on='qid')['group']
    _,held=next(GroupKFold(4).split(qs,groups=groups))
    qs=qs.iloc[held].sample(frac=1,random_state=42)
if args.limit:qs=qs.head(args.limit)
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
outpath=root/f'llm-{args.split}.csv'
done=set(pd.read_csv(outpath).qid) if outpath.exists() else set()
instructions={'number':'число без единиц', 'date':'дату в формате YYYY-MM-DD', 'status':'done (уже выполнено), promised (пока обещано), postponed (перенесено) или cancelled (отменено)', 'choice':'только букву a, b, c или d', 'yesno':'yes или no'}
def shorten(text,question):
    if len(text)<=740:return text
    keys={w[:5] for w in re.findall(r'[а-яё]{3,}',question.lower())}
    sentences=re.split(r'(?<=[.!?])\s+|\n+',text)
    scores=[len(keys&{w[:5] for w in re.findall(r'[а-яё]{3,}',s.lower())}) for s in sentences]
    chosen=sorted(sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:4])
    return ' '.join(sentences[i] for i in chosen)[:850]
def infer(r):
    ids=[int(i) for i in r.retrieved.split()]
    passages=[]
    for j in ids:
        p=corpus.loc[j]
        assert str(p.date)<=r.asked_at
        passages.append(f'{p.date}. '+shorten(p.text,r.question))
    prompt=(f'Ответь на вопрос по выдержкам городского архива по состоянию на {r.asked_at}. '
            'Даты и суммы могли меняться. Для обещанного, но ещё не выполненного, допустим promised. '
            'Если сведений нет, верни no_info. Сначала найди в выдержках факты и учти дату вопроса. '
            f'Выведи только ответ: {instructions[r.answer_format]}.\n'
            +'\n'.join(f'[{i+1}] {p}' for i,p in enumerate(passages))
            +f'\nВопрос: {r.question}\nЕдиницы: {r.unit}\nВарианты: {r.options}\nОтвет:')
    env=dict(os.environ,LD_LIBRARY_PATH=str(args.binary.parent)+':'+os.environ.get('LD_LIBRARY_PATH',''))
    cmd=[str(args.binary),'-m',str(args.weights),'--offline','--no-warmup','--single-turn','--simple-io',
         '--no-display-prompt','--color','off','--log-disable','--reasoning','off','--seed','42',
         '--temp','0','-n','30','-c','4096','-t',args.threads,'-tb',args.threads,'-p',prompt]
    response=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
    if response.returncode: raise RuntimeError(f'llama-cli exit {response.returncode}: {response.stderr[-300:]}')
    # The CLI wraps answers with a timing footer and may echo the input.
    ans=response.stdout.rsplit('Ответ:',1)[-1]
    ans=re.split(r'\[ Prompt:|\[prompt|\[end of text\]|Exiting',ans,flags=re.I)[0].strip().lower()
    specials=r'no_info|promised|skip'
    options={'number':r'-?\d+(?:[.,]\d+)?','date':r'\d{4}-\d{2}-\d{2}','choice':r'[abcd]','yesno':'yes|no','status':'done|postponed|cancelled'}
    matches=re.findall(r'(?<!\w)('+specials+'|'+options[r.answer_format]+r')(?!\w)',ans)
    return matches[0].replace(',','.') if matches else r.baseline
for k,r in enumerate(qs.itertuples()):
    if r.qid in done:continue
    start=time.monotonic()
    answer=infer(r)
    header=not outpath.exists()
    with outpath.open('a',newline='') as f:
        writer=csv.writer(f)
        if header:writer.writerow(['qid','answer','evidence'])
        writer.writerow([r.qid,answer,r.retrieved])
    print(k+1,len(qs),round(time.monotonic()-start,1),flush=True)
