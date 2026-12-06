"""Combine the reader's event scores with passage-window matches."""
import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from interval_pool import train, questions, root, by_id, dates, baseline
from compare import read

groups = read(root/'data/train_groups.csv').loc[train.index,'group']
original = {r['qid']:r['scores'] for r in map(json.loads,(root/'checks/event-locations.jsonl').read_text().splitlines())}
target = json.loads((root/'program-targets-train.json').read_text())

def standardize(x):
    return ((x-np.mean(x))/(np.std(x)+1e-5)).clip(-6,6)

def fields(qid, token, linked=None, search=None):
    row = questions.loc[qid]
    posts = list(token[qid][0])
    idx = by_id.get_indexer(list(map(int,posts)))
    age = (np.datetime64(row.asked_at,'D')-dates[idx]).astype('int64')
    assert age.min()>=0 and idx.min()>=0
    evidence = baseline.at[qid,'evidence'].split()
    weights = np.array([1/(1+evidence.index(p)) if p in evidence else 0 for p in posts])
    if linked is None:
        neural=np.array([standardize([s[p] for p in posts]) for s in original[qid]])
    else:
        neural=[]
        for channel in original[qid]:
            scores=dict(zip(channel,standardize(list(channel.values()))))
            neural.append([scores.get(p,-2.5) for p in posts])
        neural=np.array(neural)
    phrase = np.array([[s[p] for p in posts] for s in token[qid]])
    pub = np.log1p(age)
    refs = [t for t in target.get(qid,[]) if t.get('report_dates')]
    y=[]
    data=[]
    for role in (0,1):
        block=phrase[role]
        other=phrase[1-role]
        z=np.apply_along_axis(standardize,0,block)
        features=[neural[role],neural[role]-neural[1-role],weights,
                  pub,block,z,block-other,np.full(len(posts),role)]
        if linked is not None:
            for side in (role,1-role):
                positions={str(p):j for j,p in enumerate(linked[qid][side])}
                extra=search[qid][side]
                found={p:j for j,p in enumerate(extra)}
                features.extend([[positions.get(p,60) for p in posts],
                                 [found.get(p,60) for p in posts],
                                 [extra.get(p,0.) for p in posts]])
            features.append([p in original[qid][role] for p in posts])
        data.append(np.column_stack(features))
        good={str(t['posts'][role]) for t in refs}
        y.append(np.isin(posts,list(good)))
    return posts,data,y,neural

def score_roles(table, fit, held, expanded=False):
    eligible=[table[q] for q in train.index[fit] if q in table and all(a.any() for a in table[q][2])]
    x=np.vstack([m for _,a,_,_ in eligible for m in a])
    y=np.concatenate([m for _,_,a,_ in eligible for m in a])
    clf=CatBoostClassifier(iterations=200,depth=3,learning_rate=.045,l2_leaf_reg=8,
        auto_class_weights='SqrtBalanced',thread_count=2,verbose=False,allow_writing_files=False,random_seed=42)
    clf.fit(x,y)
    out={}
    for qid in questions.index[held]:
        if qid not in table:
            continue
        posts,feats,_,before=table[qid]
        proposed=[]
        for role in (0,1):
            p=clf.predict(feats[role],prediction_type='RawFormulaVal')
            learned, prior=(.83,.17) if expanded else (.68,.32)
            blend=1.6*(learned*standardize(p)+prior*before[role])-2.5
            proposed.append(dict(zip(posts,map(float,blend))))
        out[qid]=proposed
    return out

def write_scores(name, out):
    path=root/name
    with path.open('w') as f:
        for qid,scores in out.items():
            f.write(json.dumps({'qid':qid,'scores':scores})+'\n')
    print('Endpoint scores for',len(out),'questions in',name)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--nested',action='store_true')
    parser.add_argument('--expand',action='store_true')
    args=parser.parse_args()
    filename='endpoint-tokens-expanded.jsonl' if args.expand else 'endpoint-tokens.jsonl'
    token={r['qid']:r['features'] for r in map(json.loads,(root/'checks'/filename).read_text().splitlines())}
    assert token.keys()==original.keys()
    linked=json.loads((root/'linked-posts.json').read_text()) if args.expand else None
    search=json.loads((root/'checks/endpoint-search.json').read_text()) if args.expand else None
    table={q:fields(q,token,linked,search) for q in original}
    n=len(train)
    folds=[*GroupKFold(4).split(train,groups=groups),
           (np.arange(n),np.arange(n,len(questions)))]
    out={}
    stem='checks/event-token-roles-expanded' if args.expand else 'checks/event-token-roles'
    for k,(fit,held) in enumerate(folds):
        current=score_roles(table,fit,held,args.expand)
        out.update(current)
        if args.nested and k<4:
            for inner_fit,inner_held in GroupKFold(3).split(fit,groups=groups.iloc[fit]):
                current.update(score_roles(table,fit[inner_fit],fit[inner_held],args.expand))
            write_scores(f'{stem}-nested-{k}.jsonl',current)
    name=f'{stem}.jsonl'
    if args.nested:
        write_scores(f'{stem}-nested-4.jsonl',out)
    else:
        write_scores(name,out)

if __name__=='__main__':
    main()
