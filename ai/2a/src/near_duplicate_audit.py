"""Audit high-similarity posts without using neighboring labels to generate predictions."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test')]
posts,doc_id=np.unique(tr.text,return_inverse=True);test=te.text.unique()
def normalize(text):
    text=re.sub(r'⟦[^⟧]+⟧',' ENTITY ',text.lower().replace('ё','е'))
    return ' '.join(re.findall(r'[а-яa-z0-9]+',text))
vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,4),min_df=2,max_features=85000,dtype=np.float32,sublinear_tf=True)
x=vectorizer.fit_transform([normalize(v) for v in posts]);z=vectorizer.transform([normalize(v) for v in test])
edges=[];train_score=np.zeros(len(posts));test_score=np.zeros(len(test))
for start in range(0,len(posts),100):
    matrix=(x[start:start+100]@x.T).toarray()
    rows=np.arange(len(matrix));matrix[rows,start+rows]=0
    train_score[start:start+len(matrix)]=matrix.max(1)
    a,b=np.nonzero(matrix>=.90);edges.extend(zip(start+a,b))
for start in range(0,len(test),100):
    matrix=(z[start:start+100]@x.T).toarray()
    test_score[start:start+len(matrix)]=matrix.max(1)
for cut in [.85,.90,.95,.98]:
    print('threshold',cut,'train posts with a peer',int((train_score>=cut).sum()),'test posts with a train peer',int((test_score>=cut).sum()))
labels=pd.Categorical(tr.label,categories=['supported','contradicted','not_stated']).codes
fold=np.zeros(len(tr),int)
for k,(_,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,labels,tr.text)):fold[held]=k
row_fold=np.zeros(len(posts),int);row_fold[doc_id]=fold
if edges:
    i,j=np.asarray(edges).T
    graph=coo_matrix((np.ones(len(edges)),(i,j)),shape=(len(posts),len(posts)))
    _,family=connected_components(graph,directed=False)
else:family=np.arange(len(posts))
cross=np.zeros(len(posts),bool)
for f in np.unique(family):
    ids=np.flatnonzero(family==f)
    if len(set(row_fold[ids]))>1:cross[ids]=True
mask=~cross[doc_id]
y=pd.Categorical(tr.label,categories=['contradicted','not_stated','supported']).codes
pred=np.load(root/'compact-modern-dual-probs.npz')['train'].argmax(1)
print('posts in high-similarity families crossing neural folds',int(cross.sum()),'rows',int((~mask).sum()),'unaffected macro-F1',100*f1_score(y[mask],pred[mask],average='macro'))

clean=train_score[doc_id]<.90
np.save(root/'distinct-train-posts.npy',clean)
print('Rows outside all near-duplicate families',int(clean.sum()),'macro-F1',100*f1_score(y[clean],pred[clean],average='macro'))
