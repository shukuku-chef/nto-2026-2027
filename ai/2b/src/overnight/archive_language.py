"""Estimate event status from similar questions and the wording of retrieved reports."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from compare import read

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
groups=read(root/'data/train_groups.csv').loc[train.index,'group']
evidence=pd.concat([read(root/('grounded-support'+s+'.csv')) for s in ('-oof','')]).loc[questions.index]
posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
signal=re.compile(r'отмен|перен[её]с|перенос|состо|заверш|запуст|откр|отлож|не удалось|планир|обещ|начал|начн|прош[её]л|пройдет|будет|срок|обнов|подтверд',re.I)
stop=set('что как когда был была было были для или есть это после перед если который уже на момент дату вопроса'.split())

def stems(s):
    return {w[:5] for w in re.findall(r'[а-яё]{3,}',s.lower()) if w not in stop}

examples=[]
for row in questions.itertuples():
    query=row.question.lower()
    query_words=stems(query)
    docs=[]
    for rank,pid in enumerate(evidence.at[row.Index,'evidence'].split()):
        post=posts.loc[int(pid)]
        age=(pd.Timestamp(row.asked_at)-pd.Timestamp(post.date)).days
        assert age>=0
        for sentence in re.split(r'(?<=[.!?])\s+|\n+',post.text):
            if not sentence.strip():continue
            score=len(stems(sentence)&query_words)/np.sqrt(2+len(stems(sentence)))+.12*bool(signal.search(sentence))-.08*rank
            docs.append((score,age,sentence))
    docs.sort(key=lambda t:-t[0])
    def joined(items):return ' '.join(s for _,_,s in items)
    recent=sorted(docs[:10],key=lambda t:t[1])
    examples.append([query,joined(docs[:2]),joined(docs[:8]),joined(recent[:3])])
examples=np.array(examples,dtype=object)
labels=train.answer.to_numpy()
formats=questions.answer_format.to_numpy()
result=evidence.copy()
result['answer']='skip'
scores={}
for fit,held in [*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(questions)))]:
    for fmt in ('status','yesno','choice'):
        a=fit[formats[fit]==fmt]
        b=held[formats[held]==fmt]
        if not len(b):continue
        choice=fmt=='choice'
        if choice:
            # Learn whether the description of an option is supported in the retrieved text.
            def options(idx):
                return [[o[2:].strip().lower() for o in json.loads(v)] for v in questions.options.iloc[idx]]
            def choice_view(idx):
                view=[]
                for i,opts in zip(idx,options(idx)):
                    for text in opts:
                        terms=stems(text)
                        view.append([text+' '+examples[i,0],text+' '+examples[i,1],
                                     ' '.join(sorted(terms & stems(examples[i,2])))+' совпадение',
                                     ' '.join(sorted(terms & stems(examples[i,3])))+' совпадение'])
                return np.array(view)
            xfit,xtest=choice_view(a),choice_view(b)
            y=np.array([labels[i]==k for i in a for k in 'abcd'])
        else:
            xfit,xtest=examples[a],examples[b]
            y=labels[a]
        tr=[];te=[]
        for j,weight in enumerate([1.,1.,.8,.7]):
            v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),sublinear_tf=True,min_df=2,max_features=32000)
            tr.append(weight*v.fit_transform(xfit[:,j]))
            te.append(weight*v.transform(xtest[:,j]))
        x=normalize(hstack(tr).tocsr())
        z=normalize(hstack(te).tocsr())
        m=LogisticRegression(C=8,max_iter=500,random_state=42).fit(x,y)
        prob=m.predict_proba(z)
        sim=(z@x.T).toarray()
        for k,r in enumerate(sim):
            near=np.argsort(-r,kind='stable')[:12]
            w=np.exp(12*(r[near]-r[near].max()))
            dist=np.array([w[y[near]==c].sum() for c in m.classes_])/w.sum()
            prob[k]=.75*prob[k]+.25*dist
        if choice:
            prob=prob[:,list(m.classes_).index(True)].reshape(-1,4)
            classes=list('abcd')
        else:classes=m.classes_.tolist()
        for idx,p in zip(b,prob):
            qid=questions.index[idx]
            result.at[qid,'answer']=classes[int(np.argmax(p))]
            scores[qid]=dict(zip(classes,p.tolist()))
for frame,suffix in [(train,'-oof'),(test,'')]:
    result.loc[frame.index].to_csv(root/f'language{suffix}.csv')
(root/'language-prob.json').write_text(json.dumps(scores))
