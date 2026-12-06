"""Fit insertion decisions to the official score change on other stories."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from rare_entity_rank_colab import (
    base, data, dates, gold, groups, posts, q, reader_folds, rows,
    score, src, submission, test, train, read,
)

dst = Path('/content/pool-score-delta')
dst.mkdir(exist_ok=True)


def merit(i, evidence):
    k = q.index[i]
    return score.score_item(gold[k], dict(answer=base.at[k,'answer'],evidence=evidence))['s']

choices = {}
for i, (old, new, features) in enumerate(rows):
    if not new or base.at[q.index[i],'answer'] in ('no_info','skip'):
        continue
    batch, evidence = [], []
    zero = np.zeros(features.shape[1],dtype=np.float32)
    retained = features[:len(old)].mean(axis=0) if old else zero
    for j in range(len(old),len(features)):
        for slot in sorted(set((0,min(2,len(old)),min(4,len(old))))):
            cand = old[:slot]+[new[j-len(old)]]+old[slot:]
            cand = cand[:5]
            removed = features[len(old)-1] if len(old)==5 else zero
            batch.append(np.r_[features[j],features[j]-retained,removed,slot,len(old)])
            evidence.append(cand)
    choices[i] = np.asarray(batch), evidence

def fit_model(fit):
    feats, targets, weights = [],[],[]
    for i in fit:
        if i not in choices:
            continue
        x, options = choices[i]
        old = merit(i, rows[i][0])
        feats.extend(x)
        delta = np.asarray([merit(i,ids)-old for ids in options])
        targets.extend(delta)
        weights.extend([gold[q.index[i]]['_w']/len(x)]*len(x))
    return HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=8, min_samples_leaf=55,
        learning_rate=.055,l2_regularization=1.5,random_state=42).fit(feats,targets,sample_weight=weights)

def suggest(model, subset):
    result = {}
    for i in subset:
        if i in choices:
            x, options = choices[i]
            scores = model.predict(x)
            best = int(scores.argmax())
            result[i] = (float(scores[best]),options[best])
    return result

folds = reader_folds(train,groups.loc[train.index],next(src.rglob('four-ids-0.json')).parent)
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
answer = base.copy()
calibration = []
with threadpool_limits(2):
    for fit,held in folds:
        prs = {}
        for a,b in GroupKFold(3).split(fit,groups=groups.loc[q.index[fit]]):
            prs.update(suggest(fit_model(fit[a]),fit[b]))
        thresholds = [1.,.04,.02,.008,.001]
        gains = np.zeros((3,len(thresholds)))
        for j,(_,b) in enumerate(GroupKFold(3).split(fit,groups=groups.loc[q.index[fit]])):
            for i in fit[b]:
                if i not in prs:
                    continue
                value, ids = prs[i]
                delta = (merit(i,ids)-merit(i,rows[i][0]))*gold[q.index[i]]['_w']
                gains[j] += [delta if value>t else 0 for t in thresholds]
        idx = int(gains.sum(0).argmax())
        threshold = thresholds[idx] if sum(gains[:,idx]>0)>=2 else 1.
        calibration.append({'threshold':threshold,'gains':gains.tolist()})
        for i,(value,ids) in suggest(fit_model(fit),held).items():
            if value>threshold:
                answer.at[q.index[i],'evidence'] = ' '.join(map(str,ids))

stages = defaultdict(lambda:np.zeros(3))
blocks = {}
for i,k in enumerate(train.index):
    item = gold[k]
    prev = merit(i,rows[i][0])
    after = merit(i,answer.at[k,'evidence'].split())
    w = item['_w']
    vector = np.array([w,w*prev,w*after])
    for key in ('all',item['level'],item['level']+'/'+item['answer_format']):
        stages[key]+=vector
    blocks.setdefault(groups.at[k],np.zeros(3))[:] += vector
blocks = np.array(list(blocks.values()))
boot = blocks[np.random.default_rng(42).integers(len(blocks),size=(4000,len(blocks)))].sum(1)
report = {'calibration':calibration,'strata':{k:{'base':100*a/w,'new':100*b/w} for k,(w,a,b) in stages.items()},
          'ci':(100*np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975])).tolist()}
for part,subset,s in [('train',train,'-oof'),('test',test,'')]:
    path=dst/f'rare-score-delta{s}.csv'
    pred=answer.loc[subset.index]
    pred.to_csv(path)
    assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),
             submission.read_csv(data/f'{part}.csv',['qid','answer_format']),set(posts.index))
    assert all(dates[int(pid)]<=subset.at[k,'asked_at'] for k,row in pred.iterrows() for pid in row.evidence.split())
    if part=='test': assert pred.index.equals(read(data/'sample_submission.csv').index)
    report[part]={'n':len(pred),'changes':int(pred.ne(base.loc[subset.index]).any(axis=1).sum()),
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(dst/'rare-score-delta-metrics.json').write_text(json.dumps(report,indent=2))
print('NTO_SCORE_DELTA',json.dumps(report),flush=True)
