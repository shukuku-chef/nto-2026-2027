"""Resolve near-miss durations from explicit dates in their source reports."""
from collections import defaultdict
from datetime import date
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score
from interval_pool import duration, events, terms
from quantities import dates as date_mentions

root = Path(__file__).resolve().parent
data = root/'data'
train,test = [read(data/f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test])
groups = read(data/'train_groups.csv').loc[train.index,'group']
gold = {r['id']:r for r in score.load_gold([str(data/'train.csv')])}
posts = pd.read_parquet(data/'corpus.parquet').set_index('post_id')
base = pd.concat([read(root/f'calendar-reader{s}.csv') for s in ('-oof','')])
linked = json.loads((root/'linked-posts.json').read_text())
posterior = json.loads((root/'duration-posterior.json').read_text())
first_report = re.compile(r'новост|сообщ|объявлени|обещани|впервые|написал',re.I)
plan = re.compile(r'план|обещ|сдвин|назнач|должн|перен[её]с',re.I)
event = re.compile(r'заработ|торжеств|состоял|прош[её]л|законч|начал|заверш|возобнов',re.I)


def match(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def candidates(qid,source,with_target):
    row=questions.loc[qid]
    primary=base.loc[qid]
    val=score.norm(primary.answer,'number')[0]
    if not isinstance(val,float) or not np.isfinite(val):
        return None
    asked=date.fromisoformat(row.asked_at)
    sides=events(row.question)
    current=primary.evidence.split()
    options=[]
    for k in range(2):
        hints=set(terms(sides[k]))
        should_report=bool(first_report.search(sides[k]))
        want_plan=bool(plan.search(sides[k]))
        ranking=sorted(source[k],key=source[k].get,reverse=True)
        ids=list(dict.fromkeys([*ranking[:6],*current[:3],*map(str,linked[qid][k][:3])]))
        dedup={}
        for rank,p in enumerate(ids):
            doc=posts.loc[int(p)]
            publication=date.fromisoformat(str(doc.date))
            assert publication<=asked
            text=doc.text.lower()
            for d,offset,kind in date_mentions(text,publication):
                if d>asked or kind in (4,5) or abs((d-publication).days)>45:
                    continue
                window=text[max(0,offset-100):offset+100]
                tokens=set(terms(window))
                overlap=len(hints&tokens)/max(len(hints),1)
                mention=kind in (1,2,3)
                relative=kind==3
                semantic=source[k].get(p,-15.)
                fields=[semantic,rank,overlap,p in current[:3],mention,relative,should_report,
                        want_plan,bool(plan.search(window)),bool(event.search(window)),
                        (d-publication).days, offset/max(len(text),1)]
                strength=semantic-.085*rank+overlap+.65*(mention!=should_report)
                strength+=.32*bool(event.search(window))*bool(mention and not want_plan)
                strength+=.32*bool(plan.search(window))*bool(mention and want_plan)
                old=dedup.get((d,p))
                if old is None or strength>old[0]:
                    dedup[d,p]=(strength,fields)
        options.append(sorted(dedup.items(),key=lambda m:m[1][0],reverse=True)[:26])

    intervals=defaultdict(list)
    gap_max=5 if row.unit=='дней' else 1
    for ((a,p),(sl,fl)),((b,q),(sr,fr)) in product(*options):
        if a>=b:
            continue
        x=duration(a,b,row.unit)
        if abs(x-val)>gap_max:
            continue
        proof=list(dict.fromkeys([p,q,*current]))[:5]
        fields=[*fl,*fr,sl+sr,abs(sl-sr),p==q,sum(r in current for r in (p,q))]
        intervals[str(x)].append((sl+sr,fields,proof))
    old=[item for n,ls in intervals.items() if match(n,primary.answer) for item in ls]
    if not old:
        return None
    old_score,old_features,_=max(old,key=lambda z:z[0])
    baseline=score.score_item(gold[qid],{'answer':primary.answer,'evidence':current})['s'] if with_target else 0
    inputs,targets,choices=[],[],[]
    for answer,paths in intervals.items():
        if match(answer,primary.answer):
            continue
        strength,features,evidence=max(paths,key=lambda z:z[0])
        diff=float(answer)-val
        prior=max((f[0] for v,f in posterior[qid].items() if match(v,answer)),default=0.)
        inputs.append([row.unit=='дней',diff,abs(diff),len(paths),len(old),strength-old_score,
                       prior,*features,*list(np.array(features)-np.array(old_features))])
        choices.append((answer,' '.join(evidence)))
        if with_target:
            gain=score.score_item(gold[qid],{'answer':answer,'evidence':evidence})['s']-baseline
            targets.append(gain)
    return np.array(inputs,dtype='float32'),np.array(targets),choices


def run():
    folds=[*GroupKFold(4).split(train,groups=groups),
           (np.arange(len(train)),np.arange(len(train),len(questions)))]
    out=base.copy()
    for fold,(fit,held) in enumerate(folds):
        lines=(root/f'checks/event-token-roles-nested-{fold}.jsonl').read_text().splitlines()
        roles={r['qid']:r['scores'] for r in map(json.loads,lines)}
        train_ids=set(questions.index[fit])
        rows={qid:candidates(qid,source,qid in train_ids) for qid,source in roles.items()}
        selected=[qid for qid in questions.index[fit] if rows.get(qid) is not None and len(rows[qid][0])]
        if not selected:
            continue
        matrices=[rows[qid][0] for qid in selected]
        x=np.vstack(matrices)
        y=np.concatenate([rows[qid][1] for qid in selected])
        w=np.concatenate([np.full(len(a),np.sqrt(gold[q]['_w'])/len(a)) for q,a in zip(selected,matrices)])
        scaler=StandardScaler().fit(x)
        ranker=Ridge(alpha=40).fit(scaler.transform(x),y,sample_weight=w)
        for qid in questions.index[held]:
            bundle=rows.get(qid)
            if bundle is None or not len(bundle[0]):
                continue
            x,_,opts=bundle
            strength=ranker.predict(scaler.transform(x))
            i=int(strength.argmax())
            if strength[i]>.11:
                out.loc[qid]=opts[i]
        print('fold',fold, 'duration questions with alternatives',len(selected),flush=True)
    for subset,suffix in [(train,'-oof'),(test,'')]:
        r=out.loc[subset.index]
        r.to_csv(root/f'anchor-dates{suffix}.csv')
        print(r.answer.ne(base.loc[subset.index,'answer']).sum(),'answer changes',suffix or 'test')
    compare(root/'calendar-reader-oof.csv',root/'anchor-dates-oof.csv')


if __name__ == '__main__':
    run()
