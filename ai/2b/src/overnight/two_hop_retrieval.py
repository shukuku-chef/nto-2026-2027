import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
stage=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
emb=next(inputs.rglob('portable-evaluation.json')).parent/'reference/2b/e5-vectors.npy'
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path.insert(0,str(data))
import score

def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')

def top(values,shown,k):
    k=min(k,len(shown))
    if not k:return []
    subset=shown[np.argpartition(-values[shown],k-1)[:k]]
    return subset[np.argsort(-values[subset],kind='stable')].tolist()


def run():
    train,test=(read(data/f'{part}.csv') for part in ('train','test'))
    q=pd.concat([train,test])
    posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id')
    ids=posts.index.to_numpy()
    stamp=pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]')
    vectors=np.load(emb,mmap_mode='r')
    corpus=vectors[len(q):]
    assert corpus.shape[0]==len(posts)
    base=pd.concat([read(stage/f'numeric-archive{s}.csv') for s in ('-oof','')])
    gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
    retrieved=[json.loads((stage/'checks'/name).read_text()) for name in
               ('planned-search-lists.json','passage-search-lists.json')]
    numerical=json.loads((stage/'checks/numeric-choice-event-candidates.json').read_text())
    asks=pd.to_datetime(q.asked_at).to_numpy(dtype='datetime64[D]')
    centres=[]
    prior=[]
    for i,question in enumerate(q.itertuples()):
        key=question.Index
        old=list(map(int,base.at[key,'evidence'].split()))
        earlier=[r[key]['rank'] for r in retrieved]
        items=list(dict.fromkeys([*old,*(p for src in earlier for p in src[:12])]))
        ix=posts.index.get_indexer(items)
        dated=stamp[ix]
        assert ix.min(initial=0)>=0 and all(dated<=asks[i])
        qv=vectors[i]
        seed=corpus[ix]
        relevant=seed@qv
        rr=np.array([sum(1/(2+ls.index(p)) for ls in [old,*earlier] if p in ls) for p in items])
        order=np.argsort(-(relevant+.12*rr),kind='stable')
        if not len(order):
            centres.append([qv,qv])
        else:
            core=seed[order[:4]].mean(0)
            head=dated[order[:min(12,len(order))]]
            first=min(head)
            last=max(head)
            mean=first+(last-first)//2
            early=[j for j in order if dated[j]<=mean][:3]
            late=[j for j in order if dated[j]>mean][:3]
            endpoints=[seed[x].mean(0) if x else core for x in (early,late)]
            centres.append([v/max(1e-6,np.linalg.norm(v)) for v in endpoints])
        prior.append(set([*old,*(p for ls in earlier for p in ls),*(p for opt in numerical.get(key,[]) for p in opt['evidence'])]))
    centres=np.asarray(centres,dtype='float32')
    decisions={}
    summary={}
    for start in range(0,len(q),16):
        stop=min(len(q),start+16)
        bank=np.column_stack([vectors[start:stop].T,centres[start:stop,0,:].T,centres[start:stop,1,:].T])
        query,left,right=np.hsplit(corpus@bank,3)
        for j,i in enumerate(range(start,stop)):
            key=q.index[i]
            shown=np.flatnonzero(stamp<=asks[i])
            qv=query[:,j]
            rates=(.62*qv+.38*left[:,j],.62*qv+.38*right[:,j])
            chosen=list(dict.fromkeys(ids[p].item() for r in rates for p in top(r,shown,40) if ids[p] not in prior[i]))[:24]
            decisions[key]={'rank':chosen}
            if key not in gold:
                continue
            item=gold[key]
            g=set(item['_G'])
            old=prior[i]
            new=old|set(chosen)
            w=item['_w']
            for name in ('all',item['level'],item['level']+':'+item['answer_format']):
                rows=summary.setdefault(name,[0.,0.,0.,0.,0.])
                for s,value in enumerate((w,w*bool(old&g),w*bool(new&g),w*len(old&g),w*len(new&g))):
                    rows[s]+=value
    (out/'two-hop-source-lists.json').write_text(json.dumps(decisions))
    report={k:dict(any_before=100*old/w,any_after=100*new/w,mean_sources_before=old_docs/w,mean_sources_after=new_docs/w)
            for k,(w,old,new,old_docs,new_docs) in summary.items()}
    (out/'two-hop-recall.json').write_text(json.dumps(report,indent=2))
    for key in ('all','heavy','heavy:number','heavy:yesno'):
        print(key,report[key],flush=True)


with threadpool_limits(2):
    run()
