"""Look up quantities and dates in the archive once an answer has been proposed."""
import argparse
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from compare import read
from quantities import dates as date_mentions, factor

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('source',default='token-pair-reranked',nargs='?')
parser.add_argument('output',default='literal-posts',nargs='?')
args=parser.parse_args()
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
base=pd.concat([read(root/f'{args.source}{s}.csv') for s in ('-oof','')]).loc[questions.index]
posts=pd.read_parquet(root/'data/corpus.parquet',columns=['post_id','date','text'])
post_ids=posts.post_id.to_numpy()
days=pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]')
vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
assert len(vectors)==len(questions)+len(posts)
docs=vectors[len(questions):]
numeric = re.compile(
    r'(?<![\w\d])[+-]?\d+(?:[ \xa0]\d{3}(?!\d))*(?:[.,]\d+)?'
    r'(?:\s*[-–]?\s*(?:млрд|миллиард\w*|млн|миллион\w*|тыс\w*))?', re.I)
scales=re.compile(r'млрд|миллиард|млн|миллион|тыс',re.I)
iso=re.compile(r'\b20\d\d-[01]\d-[0-3]\d\b')

amounts=[]
dkeys=[]
for i,row in enumerate(posts.itertuples(index=False)):
    content=row.text.lower().replace('ё','е')
    for m in numeric.finditer(content):
        span=m[0]
        scale=scales.search(span)
        raw=(span[:scale.start()].rstrip(' -–') if scale else span).replace(' ','').replace('\xa0','').replace(',','.')
        try:
            v=float(raw)
            if np.isfinite(v):
                amounts.append((v,i,not scale))
                if scale:
                    amounts.append((v*factor(scale[0]),i,True))
        except ValueError:
            continue
    pub=date.fromisoformat(str(row.date))
    for day,_,kind in date_mentions(content,pub):
        dkeys.append((day.toordinal(),i,kind in (1,2)))
    for m in iso.finditer(content):
        try:
            dkeys.append((date.fromisoformat(m[0]).toordinal(),i,True))
        except ValueError:
            continue

def index(rows):
    a=np.asarray(rows,dtype='float64')
    order=np.argsort(a[:,0],kind='stable')
    return a[order,0],a[order,1].astype('int32'),a[order,2].astype('bool')

num,cal=index(amounts),index(dkeys)
del amounts,dkeys
print('Indexed',len(posts),'posts, numeric mentions',len(num[0]),'dates',len(cal[0]),flush=True)

def find(table,value,tolerance):
    a,b=np.searchsorted(table[0],[value-tolerance,value+tolerance],side='left')
    b=np.searchsorted(table[0],value+tolerance,side='right')
    return table[1][a:b],table[2][a:b]

def terms(s):
    return {t[:5] for t in re.findall(r'[а-яa-z0-9]{3,}',s.lower().replace('ё','е'))}

def get_docs(i,row,ans):
    if row.answer_format=='number':
        if row.unit.strip().lower() in {'дней','месяцев','полных месяцев','лет','год'}:
            return []
        try:
            value=float(ans)
        except ValueError:
            return []
        scale=factor(row.unit)
        idx,context=find(num,value*scale,abs(value*scale)*.01)
        if scale!=1:
            raw,_=find(num,value,abs(value)*.01)
            idx=np.r_[idx,raw]
            context=np.r_[context,np.zeros(len(raw),dtype=bool)]
    elif row.answer_format=='date':
        try:
            value=date.fromisoformat(ans).toordinal()
        except ValueError:
            return []
        idx,context=find(cal,value,0.)
    else:
        return []
    valid=days[idx]<=np.datetime64(row.asked_at,'D')
    idx,context=idx[valid],context[valid]
    if not len(idx):
        return []
    priority={int(p):bool(c) for p,c in zip(idx[~context],context[~context])}
    priority.update({int(p):True for p in idx[context]})
    idx=np.fromiter(priority,dtype='int32')
    weights=np.fromiter(priority.values(),dtype='float32')
    sims=docs[idx]@vectors[i]
    p=sims+.035*weights
    k=min(32,len(idx))
    top=np.argpartition(-p,k-1)[:k]
    q=terms(row.question)
    ranks=[]
    for j in top:
        ix=idx[j]
        body=posts.text.iat[ix]
        tokens=terms(body)
        overlap=len(tokens&q)/max(1,len(q))
        age=int((np.datetime64(row.asked_at,'D')-days[ix]).astype('int32'))
        rank=float(p[j])+.18*overlap-.01*np.log1p(age)
        ranks.append((rank,int(post_ids[ix])))
    return [str(pid) for _,pid in sorted(ranks,reverse=True)[:5]]

out=base.copy()
out['evidence']=''
new=0
for i,row in enumerate(questions.itertuples()):
    found=get_docs(i,row,base.answer.iat[i])
    if not found:continue
    out.iat[i,out.columns.get_loc('evidence')]=' '.join(found)
    new+=1
print('Questions with a literal result:',new,flush=True)
for table,suffix in [(train,'-oof'),(test,'')]:
    out.loc[table.index].to_csv(root/f'{args.output}{suffix}.csv')
