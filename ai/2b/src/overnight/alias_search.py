"""Use entities named by one report to search for the second half of a question."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from compare import read, score
from interval_pool import events, terms

root=Path(__file__).resolve().parent
data=root/'data'
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
questions=pd.concat([train,test])
corpus=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text'])
dates=pd.to_datetime(corpus.date).to_numpy(dtype='datetime64[D]')
ids=corpus.post_id.to_numpy()
positions=pd.Index(ids)
vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
old=np.load(root.parent/'retrieval-candidates.npz')['idx']
planned=json.loads((root/'checks/planned-search-lists.json').read_text())
passage=json.loads((root/'checks/passage-search-lists.json').read_text())
base=pd.concat([read(root/f'calendar-reader{s}.csv') for s in ('-oof','')])
quotes=re.compile(r'«([^«»\n]{4,60})»|"([^"\n]{4,60})"')
names=re.compile(r'\b[А-ЯЁ][а-яё]{3,}(?:\s+(?:имени\s+|им\.\s+)?[А-ЯЁ][а-яё]{3,}){1,2}\b')
place=re.compile(r'\b(?:улиц\w*|площад\w*|станци\w*|район\w*|имени|город\w*)\s+([А-ЯЁ][а-яё]{4,})')
route=re.compile(r'\b(?:маршрут\w*|автобус\w*|трамва\w*)\s*(?:№\s*)?(\d{1,3}[а-я]?)\b',re.I)
relative=re.compile(r'\b(?:куда|откуда|котор\w+|чей|чья|где|до того как|по сравнению с)\b')


def phrases(text):
    out=[next(v for v in m.groups() if v is not None) for m in quotes.finditer(text)]
    out.extend(names.findall(text))
    out.extend(place.findall(text))
    out.extend('маршрут '+v for v in route.findall(text))
    return list(dict.fromkeys(out))


def subqueries(text):
    parts=events(text)
    if parts[0]!=parts[1]:
        return parts
    half=relative.split(text,maxsplit=1)
    return half if len(half)==2 and len(half[-1].split())>=3 else [text]


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    tokenizer=TfidfVectorizer(analyzer=terms,min_df=2,sublinear_tf=True,dtype=np.float32)
    docs=tokenizer.fit_transform(corpus.text.fillna(''))
    word_id=tokenizer.vocabulary_
    weights=tokenizer.idf_
    gold=score.load_gold([str(data/'train.csv')])
    summary=np.zeros(4,dtype=int)
    tables={}
    for i,r in enumerate(questions.itertuples()):
        searches=[]
        priority={}
        if r.level!='light' and r.answer_format in ('number','date','status','choice'):
            compact=[*map(int,base.at[r.Index,'evidence'].split()[:3]),
                     *planned[r.Index]['rank'][:4],*passage[r.Index]['rank'][:3]]
            index=positions.get_indexer(list(dict.fromkeys(compact)))
            qwords=set(terms(r.question))
            aliases=defaultdict(list)
            for rank,k in enumerate(index):
                assert k>=0 and dates[k]<=np.datetime64(r.asked_at,'D')
                for alias in phrases(corpus.text.iat[k][:1300]):
                    words={t for t in terms(alias) if t in word_id}
                    new=words-qwords
                    if not new:
                        continue
                    rarity=np.mean([weights[word_id[t]] for t in new])
                    if rarity<5.2:
                        continue
                    aliases[alias].append((float(rarity),rank,k))
            def value(a):
                p=aliases[a]
                return .6*max(t[0] for t in p)+.55*len(p)-.2*min(t[1] for t in p)
            aliases=sorted(aliases,key=value,reverse=True)[:5]
            if aliases:
                parts=subqueries(r.question)
                spellings=[(alias,part) for alias in aliases for part in parts]
                short=tokenizer.transform([a+' '+a+' '+p for a,p in spellings])
                query=tokenizer.transform([r.question])
                lexical=(docs@query.T).toarray().ravel()
                dense=vectors[len(questions):]@vectors[i]
                eligible=np.flatnonzero(dates<=np.datetime64(r.asked_at,'D'))
                key_list=(docs@short.T).toarray().T
                entity=(docs@tokenizer.transform([a for a,_ in spellings]).T).toarray().T
                for n,raw in enumerate(key_list):
                    combined=.56*raw+.21*lexical+.23*dense
                    eligible_with_alias=eligible[entity[n,eligible]>.035]
                    take=min(12,len(eligible_with_alias))
                    if not take:
                        continue
                    scores=combined[eligible_with_alias]
                    ix=eligible_with_alias[np.argpartition(-scores,take-1)[:take]]
                    ix=ix[np.argsort(-combined[ix],kind='stable')]
                    ranked=list(map(int,ids[ix]))
                    searches.append(ranked)
                    for j,p in enumerate(ranked):
                        priority[p]=priority.get(p,0)+(1.0-.08*(n//len(parts)))/(3+j)
        found=sorted(priority,key=priority.get,reverse=True)[:36]
        tables[r.Index]=dict(rank=found,lists=searches or [[]])
        if i<len(train) and gold[i]['_G'] and searches:
            target=set(gold[i]['_G'])
            previous={int(ids[j]) for j in old[i] if j>=0}
            existing=previous|set(planned[r.Index]['rank'])|set(passage[r.Index]['rank'])
            now=set(found)
            summary += [1,bool(target&existing),bool(target&now),bool(target&(existing|now))]
        if i and i%200==0:
            print('Searched',i,flush=True)
    print('Evaluated, old recall, aliases alone, with aliases:',summary.tolist(),flush=True)
    args.output.write_text(json.dumps(tables))


if __name__=='__main__':
    run()
