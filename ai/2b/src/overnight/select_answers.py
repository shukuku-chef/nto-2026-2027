"""Combine independent answer suggestions and score on held-out stories."""
import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from compare import read, compare

here = Path(__file__).resolve().parent
data = here/'data'
sys.path.insert(0,str(data))
import score
import submission

parser = argparse.ArgumentParser()
parser.add_argument('name')
parser.add_argument('--readers',nargs='*',default=[])
parser.add_argument('--grounded',action='store_true')
parser.add_argument('--judge-scores',action='store_true')
args = parser.parse_args()
train,test = [read(data/f'{part}.csv') for part in ('train','test')]
q = pd.concat([train,test])
base = here.parent
def predictions(stem):
    p = Path(stem)
    return pd.concat([read(p.parent/(p.name+suffix+'.csv')) for suffix in ('-oof','')]).loc[q.index]
evidence = predictions(base/'arithmetic-dense').evidence
sources = [predictions(path).answer for path in [base/'arithmetic',here/'quantities',here/'option-reader',*args.readers]]
ranker = json.loads((here/'quantity-ranks.json').read_text())
grounded = json.loads((here/'grounded-ranks.json').read_text()) if args.grounded else {}
if args.grounded:
    sources.append(predictions(here/'grounded').answer)
judge_scores=json.loads((here/'judge-scores.json').read_text()) if args.judge_scores else {}
raw = {r['qid']:r for r in map(json.loads,(here/'hybrid-choices.jsonl').read_text().splitlines())}
assert set(raw)==set(q.index)
groups = read(data/'train_groups.csv').loc[train.index,'group'].to_numpy()
gold = score.load_gold([str(data/'train.csv')])
emb = np.load(base/'e5-vectors.npy',mmap_mode='r')[:len(q)]
similarity = emb @ emb[:len(train)].T
cor = pd.read_parquet(data/'corpus.parquet').set_index('post_id')
fixed = {'status':['done','promised','postponed','cancelled'],'choice':list('abcd'),'yesno':['yes','no']}
forms = ['number','date','yesno','choice','status']
special = ['no_info','promised','done','postponed','cancelled','yes','no']
def terms(s):
    return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
def number(value):
    try: return float(value)
    except ValueError: return None

keys,xs,targets,ap = [],[],[],[]
for i,r in enumerate(q.itertuples()):
    names = raw[r.Index]['values']
    logits = np.array(raw[r.Index]['scores'])
    pr = softmax(logits,axis=1)
    probs = pr.mean(0)
    pool = dict(ranker.get(r.Index,[]))
    judge=judge_scores.get(r.Index,{})
    judge_opts=judge.get('options',[])
    judge_prob=softmax(judge['logits']) if judge_opts else np.array([])
    ground = dict(grounded.get(r.Index,[]))
    proposals = [s.iat[i] for s in sources]
    candidates = list(dict.fromkeys(proposals+names+judge_opts+list(pool)+list(ground)+fixed.get(r.answer_format,[])+['no_info','promised']))
    candidates = [s for s in candidates if s!='skip' and submission.valid_answer(s,r.answer_format)]
    docs = [cor.loc[int(j)] for j in evidence.iat[i].split()]
    text = [str(d.text).lower().replace(',','.') for d in docs]
    ages = [(pd.Timestamp(r.asked_at)-pd.Timestamp(d.date)).days for d in docs]
    assert all(v>=0 for v in ages)
    ev = evidence.iat[i].split()
    if i<len(train):
        ap.append(score.ap5(list(map(int,ev)),gold[i]['_G']) if gold[i]['_G'] else 0)
    options = json.loads(r.options) if r.answer_format=='choice' else []
    feats,labels = [],[]
    for a in candidates:
        index = names.index(a) if a in names else -1
        val = number(a)
        vote = [a==s for s in proposals]
        fuzzy = [val is not None and number(s) is not None and score.correct(val,number(s),'number') for s in proposals]
        if options and a in list('abcd') and len(options)>ord(a)-97:
            tokens = terms(options[ord(a)-97][2:])
            hits = [len(tokens & terms(t))/max(1,len(tokens)) for t in text]
        else:
            rx = r'(?<!\d)'+re.escape(a)+r'(?!\d)'
            hits = [float(bool(re.search(rx,t))) if val is not None else 0 for t in text]
        flags = [float(w in r.question.lower()) for w in ('между','прош','раньше','позже','сколько раз','разниц','всего','измен','полных','больше')]
        ground_features = ([ground.get(a,-15),list(ground).index(a) if a in ground else 20,
                           max(ground.values(),default=0)] if args.grounded else [])
        judge_features=[]
        if args.judge_scores:
            jj=judge_opts.index(a) if a in judge_opts else -1
            judge_features=[judge_prob[jj] if jj>=0 else 0,judge_prob.max(),
                            int(np.sum(judge_prob>judge_prob[jj])) if jj>=0 else 15]
        feats.append([*judge_features,*ground_features,*vote,sum(vote),sum(fuzzy),*fuzzy,
                      probs[index] if index>=0 else 0,*(pr[:,index] if index>=0 else [0,0]),
                      probs.max(),int(index>=0),index,pool.get(a,0),list(pool).index(a) if a in pool else 20,
                      max(pool.values(),default=0),*[(a==w) for w in special],
                      *(r.answer_format==f for f in forms),*flags,len(ev),min(ages,default=2000),
                      max(ages,default=2000),np.median(ages) if ages else 2000,
                      max(hits,default=0),sum(hits),hits[0] if hits else 0,
                      np.log1p(abs(val)) if val is not None else 0,len(candidates)])
        if i<len(train):
            labels.append(score.correct(score.norm(a,r.answer_format)[0],score.norm(r.answer,r.answer_format)[0],r.answer_format))
    keys.append(candidates)
    xs.append(np.array(feats,dtype='f'))
    targets.append(labels)

def priors(i,fit):
    r = q.iloc[i]
    same = fit[train.answer_format.iloc[fit].values==r.answer_format]
    if i<len(train): same = same[groups[same]!=groups[i]]
    sim = similarity[i,same]+.1*((train.unit.iloc[same].values==r.unit) & bool(r.unit))
    idx = np.argsort(-sim,kind='stable')[:32]
    probs = softmax(sim[idx]*25)
    answers = [score.norm(v,r.answer_format)[0] for v in train.answer.iloc[same[idx]]]
    prior = []
    for a in keys[i]:
        value = score.norm(a,r.answer_format)[0]
        ok = [score.correct(value,t,r.answer_format) for t in answers]
        prior.append([probs@ok,float(np.mean(ok)),max((s for s,v in zip(sim[idx],ok) if v),default=0)])
    return np.column_stack([xs[i],prior])

folds = list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
answer = np.full(len(q),'',dtype=object)
conservative = answer.copy()
for fold,(fit,held) in enumerate(folds):
    train_x = np.vstack([priors(i,fit) for i in fit])
    label = np.concatenate([targets[i] for i in fit])
    weights = np.concatenate([np.full(len(keys[i]),np.sqrt(gold[i]['_w'])/np.sqrt(len(keys[i]))) for i in fit])
    clf = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=40,
                                          l2_regularization=7,random_state=42)
    clf.fit(train_x,label,sample_weight=weights)
    # AP contributes to the score even when the answer is wrong.
    def context(i):
        return [len(keys[i]),*xs[i].max(0)]
    evidence_model = HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=5,
                                                   l2_regularization=6,random_state=42)
    evidence_model.fit([context(i) for i in fit],np.array(ap)[fit])
    avg_ap = evidence_model.predict([context(i) for i in held]).clip(0,1)
    held_x = [priors(i,fit) for i in held]
    probs = clf.predict_proba(np.vstack(held_x))[:,1]
    chunks = np.split(probs,np.cumsum(list(map(len,held_x)))[:-1])
    for i,prob,quality in zip(held,chunks,avg_ap):
        k = prob.argmax()
        answer[i] = keys[i][k]
        conservative[i] = 'skip' if .95*prob[k]-.35+.3*quality < -.175 else answer[i]
for tag,values in [('',answer),('-skip',conservative)]:
    frame = pd.DataFrame({'answer':values,'evidence':evidence},index=q.index)
    for subset,suffix in [(train,'-oof'),(test,'')]:
        frame.loc[subset.index].to_csv(here/(args.name+tag+suffix+'.csv'))
    compare(base/'arithmetic-dense-oof.csv',here/(args.name+tag+'-oof.csv'))
