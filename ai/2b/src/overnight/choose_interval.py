"""Use the two document scores to choose a duration or keep the general reader's answer."""
import argparse
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from interval_pool import baseline, duration, posts, proposals, questions, root, train, test
from compare import read, score

parser=argparse.ArgumentParser()
parser.add_argument('--locations',default='checks/event-locations.jsonl')
parser.add_argument('--output',default='event-durations')
parser.add_argument('--nested',action='store_true')
parser.add_argument('--nested-stem',default='checks/event-token-roles')
parser.add_argument('--pair-evidence',action='store_true')
args=parser.parse_args()

post_date = pd.to_datetime(posts.date).set_axis(posts.post_id)
def load_locations(name):
    lines=(root/name).read_text().splitlines()
    out={r['qid']:r['scores'] for r in map(json.loads,lines)}
    assert len(out)==len(lines) and out.keys()<=proposals.keys()
    return out

locations=load_locations(args.locations) if not args.nested else None
if locations is not None:
    assert locations.keys()==proposals.keys()
readers = [pd.concat([read(root/f'cloud-restricted4{view}{suffix}.csv') for suffix in ('-oof','')]) for view in ('','-v1','-v2')]
groups = read(root/'data/train_groups.csv').loc[train.index,'group']
if args.pair_evidence:
    from scipy.special import softmax
    from interval_pool import by_id
    vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
    inferred=[json.loads((root/f'{name}.json').read_text()) for name in ('linked-intervals','duration-posterior')]


def equal(a,b):
    return score.correct(score.norm(a,'number')[0], score.norm(b,'number')[0],'number')

def make_features(qid,locations):
    row = questions.loc[qid]
    prior = proposals[qid]
    old = baseline.at[qid,'answer']
    first, last = [{int(p):v for p,v in side.items()} for side in locations[qid]]
    left = sorted(first,key=first.get,reverse=True)[:11]
    right = sorted(last,key=last.get,reverse=True)[:11]
    leading = list(map(int,baseline.at[qid,'evidence'].split()))
    possible = {}
    if args.pair_evidence:
        docs=np.unique([*left,*right,*(p for d in prior.values() for p in d[1:])])
        emb=dict(zip(docs,vectors[len(questions)+by_id.get_indexer(docs)]))
        left_prob=dict(zip(left,softmax([first[a] for a in left])))
        right_prob=dict(zip(right,softmax([last[b] for b in right])))
        total={}

    for a,b in [(a,b) for a in left for b in right]+[tuple(v[1:]) for v in prior.values()]:
        if a not in first or b not in last or post_date[a]>=post_date[b]:
            continue
        val = str(duration(post_date[a],post_date[b],row.unit))
        f = first[a]+last[b]
        if args.pair_evidence:
            same=float(emb[a]@emb[b])
            f+=1.2*(same-.8)
            amount=left_prob.get(a,0)*right_prob.get(b,0)
            total[val]=total.get(val,0)+amount
        if val not in possible or f>possible[val][0]:
            possible[val]=(f,a,b)
    options = list(dict.fromkeys([old,*possible]))
    x=[]
    witnesses=[]
    for val in options:
        pair = possible.get(val)
        if pair:
            logit,a,b=pair
            doc_features=[logit,first[a],last[b],first[a]-last[a],last[b]-first[b],
                          int(a in leading),int(b in leading)]
            witnesses.append((a,b))
        else:
            doc_features=[-30]*5+[0,0]
            witnesses.append(())
        votes = [equal(val,t.at[qid,'answer']) for t in readers]
        features=[val==old,*votes,sum(votes),row.unit=='дней',val in prior,prior.get(val,[-12])[0],*doc_features]
        if args.pair_evidence:
            supported=[next((1/(j+1) for j,n in enumerate(t[qid]) if equal(val,n)),0) for t in inferred]
            neighbours=sum(v for k,v in total.items() if equal(val,k))
            if pair:
                evidence=[float(emb[a]@emb[b]),min(first[a],last[b]),abs(first[a]-last[b]),
                          left.index(a) if a in left else 15,right.index(b) if b in right else 15]
            else:
                evidence=[0,-10,0,15,15]
            features.extend([total.get(val,0),neighbours,*supported,*evidence])
        x.append(features)
    return options,np.array(x),witnesses

cache={qid:make_features(qid,locations) for qid in locations} if locations is not None else None
out=baseline.copy()
folds=[*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(questions)))]
for k,(fit,held) in enumerate(folds):
    if args.nested:
        records=load_locations(f'{args.nested_stem}-nested-{k}.jsonl')
        cache={qid:make_features(qid,records) for qid in records}
    xx=[];yy=[];ww=[]
    for qid in train.index[fit]:
        if qid not in cache:
            continue
        opts,x,_=cache[qid]
        correct=[equal(a,train.at[qid,'answer']) for a in opts]
        xx.append(x)
        yy.extend(correct)
        ww.extend([1 / np.sqrt(len(opts))]*len(opts))
    model=CatBoostClassifier(iterations=200,depth=3,learning_rate=.04,l2_leaf_reg=8,
        random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
    model.fit(np.vstack(xx),yy,sample_weight=ww)
    for qid in questions.index[held]:
        if qid not in cache:
            continue
        opts,x,pairs=cache[qid]
        best=int(model.predict_proba(x)[:,1].argmax())
        if best==0:
            continue
        out.at[qid,'answer']=opts[best]
        ids=[*map(str,pairs[best]),*out.at[qid,'evidence'].split()]
        out.at[qid,'evidence']=' '.join(list(dict.fromkeys(ids))[:5])
for frame,suffix in [(train,'-oof'),(test,'')]:
    out.loc[frame.index].to_csv(root/f'{args.output}{suffix}.csv')
