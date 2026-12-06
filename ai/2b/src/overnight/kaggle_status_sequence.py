"""Infer a status from a sequence of dated reports, with a calibration control."""
from collections import Counter, defaultdict
import json
from math import log1p
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
archive = next(inputs.rglob('portable-evaluation.json')).parent / 'reference/2b'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
import submission
from focus_grounding import stems
from split_by_ids import reader_folds

LABELS = ('no_info','promised','postponed','cancelled','done')
CUES = tuple(re.compile(rx) for rx in (
    r'\b(?:планиру\w*|состоится|откроется|запланир\w*|намеч\w*|назначен\w*|должн\w*|готовится)\b',
    r'(?<!не )\b(?:перенес\w*|перенос\w*|отлож\w*|смещ\w*|сдвин\w*)\b',
    r'(?<!не )\b(?:отмен\w*|не состоится|проводиться не будет|отказались от проведения)\b',
    r'(?<!не )\b(?:состоял\w*|открыли|открыл\w*|заверш\w*|прошел|прошла|запустили|ввели в эксплуатац\w*)\b',
))
STAY = np.array([[.76,.18,.025,.02,.015], [.01,.72,.10,.05,.12], [.01,.15,.65,.05,.14],
                 [.01,.09,.04,.82,.04], [.008,.015,.006,.006,.965]], dtype=float)
STOP = {'каков','стату','соста','мероп','событ','срок','откры','проек','работ'}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def timeline(by_day):
    p = np.array([.90,.06,.015,.01,.015])
    posteriors = [p.copy()]
    for day, strength in sorted(by_day.items()):
        evidence = np.r_[0.,strength]
        if np.max(evidence) < .6:
            continue
        p = (p @ STAY) * np.exp(evidence)
        p /= p.sum()
        posteriors.append(p.copy())
    return p, np.max(posteriors,axis=0), len(posteriors)-1


def run():
    train, test = (read(data / f'{part}.csv') for part in ('train','test'))
    q = pd.concat([train,test])
    current = pd.concat([read(root / f'numeric-archive{s}.csv') for s in ('-oof','')]).loc[q.index]
    started = {r['id']:r for r in score.load_gold([str(data/'train.csv')])}
    old = [pd.concat([read(source/'alternatives'/f'{name}{s}.csv') for s in ('-oof','')])
           for name in ('cloud-restricted4-v1','cloud-restricted4-v2','complete-answer-evidence')]
    lists = [json.loads((root/'checks'/f'{name}-search-lists.json').read_text()) for name in ('planned','passage')]
    logits = json.loads((source/'complete-answer-scores.json').read_text())
    posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    vectors = np.load(archive/'e5-vectors.npy',mmap_mode='r')
    stage = {}
    for i, row in enumerate(q.itertuples()):
        if row.answer_format != 'status':
            continue
        qid = row.Index
        anchor = current.loc[qid]
        refs = list(map(int,anchor.evidence.split()))
        ranked = [ls[qid]['rank'][:12] for ls in lists]
        candidates = list(dict.fromkeys([*refs,*[p for docs in ranked for p in docs]]))
        positions = posts.index.get_indexer(candidates)
        assert (positions >= 0).all()
        similarity = vectors[len(q)+positions]@vectors[i]
        vocab = stems(row.question) - STOP
        records = []
        freq = Counter()
        for pid, sim, post in zip(candidates,similarity,posts.iloc[positions].itertuples()):
            assert str(post.date) <= row.asked_at
            sentences = [x.lower().replace('ё','е') for x in re.split(r'(?<=[.!?])\s+|\n+',post.text)]
            tokens = [stems(x) for x in sentences]
            match = set.union(set(),*tokens)&vocab
            freq.update(match)
            records.append((pid,float(sim),str(post.date), tokens,sentences))
        weights = {t:1+log1p(len(candidates)/(1+freq[t])) for t in vocab}
        norm = max(sum(weights.values()),1.)
        daily = defaultdict(lambda:np.zeros(4))
        strengths = [[] for _ in range(4)]
        for pid,sim,date,passages,texts in records:
            seen = set.union(set(),*passages)&vocab
            match = sum(weights[t] for t in seen)/norm
            old_rank = 1/(1+refs.index(pid)) if pid in refs else 0.
            relative = [1/(1+ls.index(pid)) if pid in ls else 0. for ls in ranked]
            for k, cue in enumerate(CUES):
                values = [sum(weights[t] for t in vocab & tokens)/norm for tokens,text in zip(passages,texts) if cue.search(text)]
                if not values:
                    continue
                overlap = max(values)
                if overlap < .12 and (match < .42 or not old_rank):
                    continue
                relevance = 2.8*overlap+.75*match+.23*old_rank+.28*max(relative)+.5*max(0.,sim-.72)
                daily[date][k] = max(daily[date][k],relevance)
                strengths[k].append((relevance,date,pid))
        posterior, peaked, steps = timeline(daily)
        known = logits[qid]
        log = dict(zip(known['options'],known['logits']))
        votes = [r.at[qid,'answer'] for r in old]
        item = started.get(qid)
        prev = score.score_item(item,dict(answer=anchor.answer,evidence=refs))['s'] if item else 0.
        rows = []
        for k,label in enumerate(LABELS):
            cue = sorted(strengths[k-1],reverse=True) if k else []
            evidence = list(dict.fromkeys([*(r[2] for r in cue[:2]),*refs]))[:5] if k else []
            if k and not cue:
                continue
            display = dict(answer=label,evidence=evidence)
            best = cue[0][0] if cue else 0.
            last = (pd.Timestamp(row.asked_at)-pd.Timestamp(max(d[1] for d in cue))).days if cue else 400.
            value = score.score_item(item,display)['s'] - prev if item else 0.
            vector = [label==anchor.answer,*[v==label for v in votes], log.get(label,-24.), log.get(label,-24.)-log.get(anchor.answer,-24.),
                      *[j==k for j in range(len(LABELS))], best,log1p(last), log1p(len(cue)),len(set(evidence)&set(refs)),
                      *[max(v,default=(0.,))[0] for v in strengths], posterior[k],peaked[k],posterior.max(),log1p(steps)]
            rows.append((vector,value,display))
        stage[i] = rows
    folds = reader_folds(train,read(data/'train_groups.csv').loc[train.index,'group'],source/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    variants = {name:current.copy() for name in ('unordered','temporal')}
    for fit, hold in folds:
        ids = [i for i in fit if i in stage]
        x,y = np.array([r[0] for i in ids for r in stage[i]]),np.array([r[1] for i in ids for r in stage[i]])
        w = np.concatenate([np.full(len(stage[i]),np.sqrt(started[q.index[i]]['_w']/len(stage[i]))) for i in ids])
        for name, result in variants.items():
            feature = slice(None,-4) if name=='unordered' else slice(None)
            model = make_pipeline(StandardScaler(),Ridge(alpha=40)).fit(x[:,feature],y,ridge__sample_weight=w)
            for i in hold:
                if i not in stage:
                    continue
                options = stage[i]
                delta = model.predict(np.array([r[0] for r in options])[:,feature])
                j = int(np.argmax(delta))
                if delta[j] > .125:
                    chosen = options[j][2]
                    result.iloc[i] = chosen['answer'],' '.join(map(str,chosen['evidence']))
    groups = read(data/'train_groups.csv').group
    def compare_rows(frame):
        return [score.score_item(item,dict(answer=frame.at[item['id'],'answer'],evidence=frame.at[item['id'],'evidence'].split())) for item in started.values()]
    original = compare_rows(current)
    results = {'baseline':score.total(original)}
    assert test.index.equals(read(data/'sample_submission.csv').index)
    for name,result in variants.items():
        pred = out/f'status-sequence-{name}.csv'
        result.loc[test.index].to_csv(pred)
        result.loc[train.index].to_csv(out/f'status-sequence-{name}-oof.csv')
        assert not submission.validate_rows(submission.read_csv(pred,['qid','answer','evidence'],exact=True),
              submission.read_csv(data/'test.csv',['qid','answer_format']),set(posts.index))
        assert all(str(posts.at[int(p),'date'])<=test.at[i,'asked_at'] for i,row in result.loc[test.index].iterrows() for p in row.evidence.split())
        scored = compare_rows(result)
        grouped = {}
        for before, after in zip(original,scored):
            totals = grouped.setdefault(groups.at[before['qid']],np.zeros(2))
            totals += before['w']*np.array([1.,after['s']-before['s']])
        blocks = np.array(list(grouped.values()))
        boot = blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
        results[name] = dict(S=score.total(scored),interval=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),
                             changed_cv=int(result.loc[train.index].ne(current.loc[train.index]).any(axis=1).sum()),
                             changed_test=int(result.loc[test.index].ne(current.loc[test.index]).any(axis=1).sum()))
    print(results,flush=True)
    (out/'status-sequence-metrics.json').write_text(json.dumps(results,indent=2))


with threadpool_limits(2):
    run()
