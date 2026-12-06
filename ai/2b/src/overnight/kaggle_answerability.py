"""Estimate when the dated archive supports an answer or just a promise."""
import json
import re
import sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
source = next(inputs.rglob('factorized-input.json')).parent
data = next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0] = [str(root),str(data)]
import score
import submission
from focus_grounding import stems
from split_by_ids import reader_folds


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')


def both(folder,name):
    return pd.concat([read(folder/f'{name}{s}.csv') for s in ('-oof','')])


def is_equal(answer,gold,fmt):
    return score.correct(score.norm(answer,fmt)[0],score.norm(gold,fmt)[0],fmt)


def run():
    train,test = (read(data/f'{s}.csv') for s in ('train','test'))
    questions=pd.concat([train,test])
    base=both(root,'numeric-archive').loc[questions.index]
    paths=sorted((source/'alternatives').glob('*-oof.csv'))
    views=[both(p.parent,p.name[:-8]).loc[questions.index] for p in paths]
    banks=[json.loads((root/'checks'/f'{name}-search-lists.json').read_text()) for name in ('planned','passage')]
    logits=json.loads((source/'complete-answer-scores.json').read_text())
    posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','text','date']).set_index('post_id')
    posts.date=posts.date.astype(str)
    groups=read(data/'train_groups.csv').loc[train.index,'group']
    folds=reader_folds(train,groups,source/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    labels=score.load_gold([str(data/'train.csv')])
    kinds=('number','date','yesno','choice','status')
    cues=[re.compile(s) for s in ('обещ|планир|собира|ожида|строит|проект','откроется|появится|будет|предстоит|к концу',
                                   'открыли|состоял|заверш|запустили|работает|введен','перенес|отлож|отмен|пока не|не удалось')]
    x, texts, actions, y, baseline = [],[],[],[],[]
    for i,r in enumerate(questions.itertuples()):
        qid=r.Index
        old=base.answer.iat[i]
        old_refs=base.evidence.iat[i].split()
        answers=[t.answer.iat[i] for t in views]
        evidence=[t.evidence.iat[i].split() for t in views]
        ordinary=[a for a in answers if a not in score.SPECIAL]
        concrete=Counter(ordinary).most_common(1)[0][0] if ordinary else old
        def refs_for(answer):
            if answer=='no_info': return []
            if answer==old: return old_refs
            if old_refs and answer=='promised': return old_refs
            votes=Counter()
            for a,ids in zip(answers,evidence):
                if a==answer:
                    for rank,p in enumerate(ids): votes[p]+=1/(1+rank)
            return list(dict.fromkeys([*[p for p,_ in votes.most_common(3)],*old_refs,
                                       *[str(p) for p in banks[0][qid]['rank'][:5]]]))[:5]
        alternatives=[(a,refs_for(a)) for a in ('no_info','promised',concrete)]
        actions.append(alternatives)
        pool=list(dict.fromkeys([*old_refs,*[str(p) for p in banks[0][qid]['rank'][:4]],
                                 *[str(p) for p in banks[1][qid]['rank'][:4]]]))[:9]
        assert all(posts.at[int(p),'date']<=r.asked_at for p in pool)
        q=stems(r.question)
        snippet=[]
        covers=[]
        ages=[]
        for p in pool:
            sentences=re.split(r'(?<=[.!?])\s+|\n+',posts.at[int(p),'text'])
            line=max(sentences,key=lambda s:len(stems(s)&q)/max(1,len(q))-.02*len(s)/500)
            snippet.append(line.lower().replace('ё','е'))
            covers.append(len(stems(line)&q)/max(len(q),1))
            ages.append((pd.Timestamp(r.asked_at)-pd.Timestamp(posts.at[int(p),'date'])).days)
        log=logits[qid]
        ll={a:float(v) for a,v in zip(log['options'],log['logits'])}
        m=max(ll.values(),default=0.)
        x.append([*[r.answer_format==s for s in kinds],old in score.SPECIAL,old=='no_info',old=='promised',
                  len(old_refs),len(q),len(set(answers)),len(set(pool)),np.log1p(min(ages,default=800)),
                  max(covers,default=0.),np.mean(covers) if covers else 0.,
                  *[sum(map(bool,(c.search(s) for s in snippet))) for c in cues],
                  *[len(set(old_refs)&set(v[:3])) for v in evidence],
                  *[np.mean([a==s for a in answers]) for s in ('no_info','promised',concrete,old)],
                  *[ll.get(s,m-20)-m for s in ('no_info','promised',old,concrete)],
                  *[int(a=='no_info')-int(a=='promised') for a in answers]])
        texts.append(r.question+' '+r.unit)
        if i<len(train):
            item=labels[i]
            assert item['id']==qid
            before=score.score_item(item,dict(answer=old,evidence=old_refs))['s']
            baseline.append(before)
            y.append([score.score_item(item,dict(answer=a,evidence=ev))['s']-before for a,ev in alternatives])
    x,y=np.array(x),np.array(y)
    weights=np.asarray([r['_w'] for r in labels])
    output=base.copy()
    for fit,held in folds:
        vector=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,sublinear_tf=True)
        words=vector.fit_transform([texts[i] for i in fit])
        hwords=vector.transform([texts[i] for i in held])
        scale=StandardScaler().fit(x[fit])
        matrix=sparse.hstack([scale.transform(x[fit]),words*5.],format='csr')
        hmat=sparse.hstack([scale.transform(x[held]),hwords*5.],format='csr')
        linear=Ridge(alpha=150,solver='lsqr').fit(matrix,y[fit],sample_weight=weights[fit])
        trees=ExtraTreesRegressor(n_estimators=140,min_samples_leaf=8,max_features=.8,n_jobs=2,random_state=42).fit(x[fit],y[fit],sample_weight=weights[fit])
        gains=.5*linear.predict(hmat)+.5*trees.predict(x[held])
        for i,v in zip(held,gains):
            old=base.answer.iat[i]
            available=[j for j,(a,_) in enumerate(actions[i]) if a!=old and (j!=2 or old in score.SPECIAL)]
            if available:
                j=max(available,key=lambda j:v[j])
                if v[j]>.12:
                    a,ev=actions[i][j]
                    output.loc[questions.index[i]]=[a,' '.join(ev)]
    for ids,suffix in ((train.index,'-oof'),(test.index,'')):
        output.loc[ids].to_csv(out/f'answerability{suffix}.csv')
    final=out/'answerability.csv'
    assert read(final).index.equals(read(data/'sample_submission.csv').index)
    assert not submission.validate_rows(submission.read_csv(final,['qid','answer','evidence'],exact=True),submission.read_csv(data/'test.csv',['qid','answer_format']),set(posts.index))
    assert all(posts.at[int(p),'date']<=test.at[i,'asked_at'] for i,r in output.loc[test.index].iterrows() for p in r.evidence.split())
    # All following diagnostics are computed only after predictions are saved.
    frontier=read(next(inputs.rglob('archive-frontier.csv')))
    categories=defaultdict(Counter)
    old=np.array(baseline)
    delta=[]
    for i,g in enumerate(labels):
        fmt=g['answer_format']
        qid=g['id']
        a=base.answer.iat[i]
        correct=is_equal(a,g['answer'],fmt)
        source_hit=bool(set(map(int,base.evidence.iat[i].split()))&set(g['_G']))
        proposed=output.loc[qid]
        delta.append(score.score_item(g,dict(answer=proposed.answer,evidence=proposed.evidence.split()))['s']-old[i])
        for part in ('all',fmt,g['level'],g['level']+':'+fmt):
            bucket=categories[part]
            bucket['weight']+=weights[i]
            cause=('correct_incomplete_evidence' if correct and old[i]<.99999 else 'perfect' if correct else
                   'missed_no_info' if g['answer']=='no_info' else 'missed_promised' if g['answer']=='promised' else
                   'false_no_info' if a=='no_info' else 'false_promised' if a=='promised' else
                   'wrong_answer_available' if frontier.at[qid,'answer_possible']=='True' else 'wrong_answer_absent')
            bucket[cause]+=weights[i]*(1-old[i])
            if g['_G'] and not source_hit:
                bucket['missing_hit_weight']+=weights[i]
                retrievable=frontier.at[qid,'source_possible']=='True'
                bucket['missing_hit_retrievable_weight' if retrievable else 'missing_hit_absent_weight']+=weights[i]
            exact_sources=list(dict.fromkeys(g['_G']))[:5]
            ceiling=score.score_item(g,dict(answer=a,evidence=exact_sources))['s']
            bucket['oracle_evidence_only']+=weights[i]*max(0.,ceiling-old[i])
            if not correct and frontier.at[qid,'answer_possible']=='True':
                bucket['wrong_but_available_weight']+=weights[i]
            if g['answer'] in ('no_info','promised'):
                bucket['gold_'+g['answer']+'_weight']+=weights[i]
            for j,name in enumerate(('oracle_no_info','oracle_promised','oracle_concrete')):
                if j!=2 or a in score.SPECIAL: bucket[name]+=weights[i]*max(0.,y[i,j])
            bucket['oracle_any']+=weights[i]*max(0.,*y[i,:2],y[i,2] if a in score.SPECIAL else 0.)
    report={k:{s:100*v/b['weight'] for s,v in b.items() if s!='weight'} for k,b in categories.items()}
    blocks=pd.DataFrame(dict(w=weights,d=np.array(delta)*weights)).groupby(groups.to_numpy()).sum().to_numpy()
    sam=blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
    result=dict(baseline=100*np.average(old,weights=weights),cv=100*np.average(old+delta,weights=weights),
                ci=(100*np.quantile(sam[:,1]/sam[:,0],[.025,.975])).tolist(),
                changed=[int((output.loc[f.index,'answer']!=base.loc[f.index,'answer']).sum()) for f in (train,test)],
                diagnostic=report)
    (out/'answerability-metrics.json').write_text(json.dumps(result,indent=2))


with threadpool_limits(2):
    run()
