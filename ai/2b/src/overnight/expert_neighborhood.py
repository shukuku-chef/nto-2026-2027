"""Use other training stories to estimate which answer sources to trust."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score

root = Path(__file__).resolve().parent
data = root / 'data'
train,test = [read(data/f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test])
groups = read(data / 'train_groups.csv').loc[train.index,'group'].to_numpy()
gold = score.load_gold([str(data/'train.csv')])
formats = questions.answer_format.to_numpy()
levels = questions.level.to_numpy()
units = questions.unit.to_numpy()
names = ('calendar-reader','three-source-metric','utility-choice','cloud-restricted4',
         'cloud-restricted4-v1','cloud-restricted4-v2','event-pair-evidence','expanded-token-evidence',
         'pair-timeline-rank','number-mentions','complete-answer-evidence','planned-answer-choice',
         'joint-proof-rank','status-timeline')
readers = [pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]).loc[questions.index]
           for name in names]
answer = np.column_stack([r.answer.to_numpy() for r in readers])
evidence = np.column_stack([r.evidence.to_numpy() for r in readers])
vectors = np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
stats = np.array([[score.score_item(g,{'answer':a,'evidence':ev.split()})['s']
                   for a,ev in zip(answer[i],evidence[i])] for i,g in enumerate(gold)])
question_weights = np.array([g['_w'] for g in gold])
kind_words = re.compile(r'\b(?:прошло|между|раньше|позже|впервые|на сколько|сколько раз|в сумме|разниц\w*|стоимост\w*|по сравнению|перенос\w*|когда|какого числа|на какой день|до какого)\b')


def shape(text):
    line = re.sub(r'\b[А-ЯЁ][а-яё]{3,}\b',' имя ',text)
    line = re.sub(r'\d+',' число ',line).lower().replace('ё','е')
    return ' '.join(line.split())


clean = [shape(q) for q in questions.question]
anchors = [set(kind_words.findall(q)) for q in clean]
tfidf = TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,dtype=np.float32,
                       sublinear_tf=True)
tfidf.fit(clean[:len(train)])
lex = tfidf.transform(clean)
sim = .6*(lex @ lex[:len(train)].T).toarray()
sim += .4*(vectors[:len(questions)] @ vectors[:len(train)].T)


def agreement(i,a,b):
    fmt = formats[i]
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)


def local(i, fit):
    pool = fit[formats[fit] == formats[i]]
    if i < len(train):
        pool = pool[groups[pool] != groups[i]]
    similarity = (sim[i,pool]+.17*(units[pool] == units[i])+.08*(levels[pool] == levels[i])
                  + .07*np.array([bool(anchors[i]&anchors[p]) for p in pool]))
    top = np.argsort(-similarity,kind='stable')[:32]
    neighbours = pool[top]
    if not len(neighbours):
        return stats[fit].mean(0),float(stats[fit,0].mean())
    weight = np.exp(9*(similarity[top]-similarity[top].max()))*np.sqrt(question_weights[neighbours])
    conditional = np.average(stats[neighbours],axis=0,weights=weight)
    baseline = float(conditional[0])
    trust = .7*conditional+.3*stats[pool].mean(0)
    return trust,baseline


def candidates(i, fit):
    old = answer[i,0],evidence[i,0]
    options = list(dict.fromkeys(zip(answer[i],evidence[i])))
    if len(options) == 1:
        return [],[],[]
    reliability,base_quality = local(i,fit)
    base_refs = set(old[1].split())
    fit_rel = np.average(stats[fit],axis=0,weights=question_weights[fit])
    features,targets = [],[]
    before = stats[i,0] if i < len(train) else 0
    for a,ev in options[1:]:
        ballots = np.array([agreement(i,a,b) for b in answer[i]])
        current = np.array([agreement(i,old[0],b) for b in answer[i]])
        same = np.array([a==b and ev==p for b,p in zip(answer[i],evidence[i])])
        supported = reliability[ballots]
        previous = reliability[current]
        refs = set(ev.split())
        count = ballots.sum()
        features.append([*(formats[i]==f for f in ('number','date','choice','status','yesno')),
                    levels[i]=='light',levels[i]=='heavy',len(anchors[i]),len(refs),len(refs&base_refs),
                    agreement(i,a,old[0]),a in score.SPECIAL,old[0] in score.SPECIAL,
                    len(options),base_quality,count,current.sum(),supported.mean()-previous.mean(),
                    supported.max()-previous.max(),reliability[same].max()-fit_rel[0],
                    *ballots,*same,*(reliability*(ballots.astype(float)-current)),*reliability])
        if i < len(train):
            proof = {'answer':a,'evidence':ev.split()}
            targets.append(score.score_item(gold[i],proof)['s']-before)
    return np.array(features,dtype='float32'),np.array(targets),options[1:]


def run():
    result = readers[0].copy()
    folds = [*GroupKFold(4).split(train,groups=groups),
             (np.arange(len(train)),np.arange(len(train),len(questions)))]
    for fit,held in folds:
        data = [(i,*candidates(i,fit)) for i in fit]
        data = [v for v in data if len(v[1])]
        x = np.vstack([v[1] for v in data])
        y = np.concatenate([v[2] for v in data])
        w = np.concatenate([np.full(len(v[2]),np.sqrt(question_weights[v[0]])/len(v[2]))
                           for v in data])
        scaler = StandardScaler().fit(x)
        model = Ridge(alpha=82).fit(scaler.transform(x),y,sample_weight=w)
        for i in held:
            x,_,opts = candidates(i,fit)
            if not len(x):
                continue
            gain = model.predict(scaler.transform(x))
            choice = int(gain.argmax())
            if gain[choice] > .11:
                result.iloc[i] = opts[choice]
    for t,s in [(train,'-oof'),(test,'')]:
        pred = result.loc[t.index]
        pred.to_csv(root/f'expert-neighborhood{s}.csv')
        print(int(pred.answer.ne(readers[0].loc[t.index,'answer']).sum()),
              'answer changes',s or 'test')
    compare(root/'calendar-reader-oof.csv',root/'expert-neighborhood-oof.csv')


if __name__ == '__main__':
    run()
