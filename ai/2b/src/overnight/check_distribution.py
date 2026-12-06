"""Estimate train/test shift using only the public fields of questions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from compare import read,score

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
source=np.arange(len(q))>=len(train)
groups=['train-'+s for s in read(root/'data/train_groups.csv').loc[train.index,'group']]+['test-'+s for s in test.question]
proba=np.zeros(len(q))
for fit,hold in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(q,source,groups):
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,sublinear_tf=True)
    cats=OneHotEncoder(handle_unknown='ignore')
    numeric=np.column_stack([q.question.str.len(),pd.to_datetime(q.asked_at).astype('int64'),q.options.str.len()])
    scale=StandardScaler()
    cat=q[['answer_format','unit']]
    x=hstack([vec.fit_transform(q.question.iloc[fit]),cats.fit_transform(cat.iloc[fit]),csr_matrix(scale.fit_transform(numeric[fit]))])
    z=hstack([vec.transform(q.question.iloc[hold]),cats.transform(cat.iloc[hold]),csr_matrix(scale.transform(numeric[hold]))])
    clf=LogisticRegression(C=1,max_iter=400).fit(x,source[fit])
    proba[hold]=clf.predict_proba(z)[:,1]
pred=read(root/'best-local-oof.csv')
gold=score.load_gold([str(root/'data/train.csv')])
samples=[score.score_item(g,{'answer':pred.at[g['id'],'answer'],'evidence':pred.at[g['id'],'evidence'].split()}) for g in gold]
s=np.array([v['s'] for v in samples])
official=np.array([v['w'] for v in samples])
odds=proba[:len(train)]/(1-proba[:len(train)])*len(train)/len(test)
weights=np.clip(odds,.25,4)
result=dict(candidate=json.loads((root/'best-local.json').read_text())['stage'],domain_auc=roc_auc_score(source,proba),
            train_formats=train.answer_format.value_counts().to_dict(),test_formats=test.answer_format.value_counts().to_dict(),
            local=100*np.average(s,weights=official),reweighted=100*np.average(s,weights=official*weights),
            effective_n=weights.sum()**2/np.sum(weights**2),weight_quantiles=np.quantile(weights,[.1,.5,.9]).tolist())
(root/'checks/distribution.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
