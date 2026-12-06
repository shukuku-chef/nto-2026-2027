"""Fit the shift from a question embedding to its supporting passages."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from compare import read,compare

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
sys.path.insert(0,str(data))
import score

def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)

class Archive:
    def __init__(self, inductive=False):
        self.inductive = inductive
        self.train,self.test=[read(data/f'{s}.csv') for s in ('train','test')]
        self.q=pd.concat([self.train,self.test])
        self.gold=score.load_gold([str(data/'train.csv')])
        self.groups=read(data/'train_groups.csv').loc[self.train.index,'group'].values
        cache=np.load(here/'timeline-features.npz')
        self.x,self.ids,self.offset=[cache[k] for k in ('x','ids','offsets')]
        self.owner=np.repeat(np.arange(len(self.q)),np.diff(self.offset))
        cor=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date'])
        self.day=pd.to_datetime(cor.date).values.astype('datetime64[D]').astype(int)
        self.asked=pd.to_datetime(self.q.asked_at).values.astype('datetime64[D]').astype(int)
        rows=pd.Series(np.arange(len(cor)),index=cor.post_id)
        self.ix=rows.loc[self.ids].values
        vectors=np.load(base/'e5-vectors.npy',mmap_mode='r')
        doc=vectors[len(self.q):]
        mu=doc.mean(0)
        self.doc=normalize(doc-mu)
        self.query=normalize(vectors[:len(self.q)]-mu)
        # The character vocabulary is fitted on questions without using answers.
        lex=TfidfVectorizer(analyzer='char',ngram_range=(3,5),sublinear_tf=True,min_df=2,dtype=np.float32)
        self.lex = lex
        if not inductive:
            z=lex.fit_transform(self.q.question)
            self.kernel=.65*(self.query@self.query.T)+.35*(z@z.T).toarray()
        self.target=np.zeros((len(self.train),self.query.shape[1]),dtype='f')
        self.usable=np.zeros(len(self.train),dtype=bool)
        self.labels=np.zeros(len(self.x),dtype=bool)
        for i,g in enumerate(self.gold):
            ix=rows.loc[g['_G']].values.astype(int)
            ix=ix[self.day[ix]<=self.asked[i]]
            if len(ix):
                self.target[i]=self.doc[ix].mean(0)-.5*self.query[i]
                self.usable[i]=True
            sl=slice(self.offset[i],self.offset[i+1])
            self.labels[sl]=np.isin(self.ix[sl],ix)

    def retrieve(self,fit,held):
        if self.inductive:
            self.lex.fit(self.q.question.iloc[fit])
            z = self.lex.transform(self.q.question)
            self.kernel = .65*(self.query@self.query.T)+.35*(z@z.T).toarray()
        anchors=fit[self.usable[fit]]
        k=self.kernel[np.ix_(anchors,anchors)].astype('d')
        k.flat[::len(k)+1]+=.8
        inv=cho_solve(cho_factor(k,lower=True),np.eye(len(k)))
        alpha=inv@self.target[anchors]
        delta=self.kernel[:,anchors]@alpha
        # The training ranker sees predictions that exclude every label of the same story.
        for group in np.unique(self.groups[fit]):
            idx=np.flatnonzero(self.groups[anchors]==group)
            if not len(idx):continue
            coefs=np.linalg.solve(inv[np.ix_(idx,idx)],alpha[idx])
            ix=fit[self.groups[fit]==group]
            correction=self.kernel[np.ix_(ix,anchors)]@inv[:,idx]@coefs
            delta[ix]-=correction
        direction=normalize(self.query+delta.astype('f'))
        extra=np.zeros((len(self.x),6),dtype='f')
        for i in np.r_[fit,held]:
            sl=slice(self.offset[i],self.offset[i+1])
            doc=self.doc[self.ix[sl]]
            if not len(doc):continue
            s=doc@direction[i]
            offset=doc@np.asarray(delta[i],dtype='f')
            extra[sl]=np.column_stack([s,s-s.max(),np.argsort(np.argsort(-s,kind='stable'),kind='stable'),
                                       offset,offset-offset.max(),doc@self.query[i]])
        features=np.column_stack([self.x,extra])
        mask=np.isin(self.owner,fit)
        clf=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=15,min_samples_leaf=40,
                                           l2_regularization=7,random_state=42)
        clf.fit(features[mask],self.labels[mask])
        mask=np.isin(self.owner,held)
        prob=np.zeros(len(self.x))
        prob[mask]=clf.predict_proba(features[mask])[:,1]
        ranks={}
        for i in held:
            sl=slice(self.offset[i],self.offset[i+1])
            order=np.argsort(-prob[sl],kind='stable')[:5]
            ranks[i]=' '.join(map(str,self.ids[sl][order]))
        return ranks

if __name__=='__main__':
    a=Archive()
    folds=list(GroupKFold(4).split(a.train,groups=a.groups))
    folds.append((np.arange(len(a.train)),np.arange(len(a.train),len(a.q))))
    rank={}
    for k,(fit,held) in enumerate(folds):
        rank.update(a.retrieve(fit,held))
        print('fold',k,flush=True)
    for subset,s in [(a.train,'-oof'),(a.test,'')]:
        pred=read(here/('grounded'+s+'.csv')).loc[subset.index]
        pred.evidence=[rank[a.q.index.get_loc(i)] for i in subset.index]
        pred.to_csv(here/('matched'+s+'.csv'))
    compare(here/'grounded-oof.csv',here/'matched-oof.csv')
