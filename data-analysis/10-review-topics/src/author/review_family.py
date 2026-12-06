"""Compare checkpoint perturbations to the verified three-model review stack."""
import argparse
import json
from scipy.special import softmax, ndtri
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, KFold
from review_stable import fit_structured, inputs, features, load, OUT, save

def main(kind):
    train,test,sample=inputs(10)
    n=len(train);y=train.topic.to_numpy()
    x,_=features(pd.concat([train,test]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    replica=old.copy();replica[:,36:42]=load('k_q4bk')
    all_blocks=np.concatenate([old.reshape(len(x),-1,6), replica[:,None,36:42]],axis=1)
    # Two independent Yandex and T-lite runs form paired checkpoints, in addition to Qwen.
    def swapped(original):
        result=original.reshape(len(x),-1,6).copy()
        result[:,[2,3,4,5]]=result[:,[4,5,2,3]]
        return result.reshape(len(x),-1)
    variants=[old,replica,swapped(old),swapped(replica)]
    def predict(a,b):
        baseline=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        struct=fit_structured(all_blocks,y,a,b,600.)
        def paired(group):
            augmented=np.concatenate([v[a] for v in group])
            model=LogisticRegression(C=.01/len(group),max_iter=3000).fit(augmented,np.tile(y[a],len(group)))
            return np.mean([model.predict_proba(v[b]) for v in group],axis=0)
        stable=(baseline+struct+paired(variants[:2]))/3
        if kind=='spline_pool':
            # Piecewise linear calibration shared across classes within each expert.
            from scipy.optimize import minimize
            from scipy.special import logsumexp
            gap=all_blocks-all_blocks.max(2,keepdims=True)
            design=np.concatenate([gap]+[np.maximum(gap,t) for t in (-1.,-3.,-6.)],axis=1)
            design=design.transpose(0,2,1)
            prior=np.zeros(design.shape[2]);prior[:gap.shape[1]]=1/gap.shape[1]
            u=design[a];onehot=np.eye(6)[y[a]]
            def objective(coef):
                bias=coef[-6:]
                h=u@coef[:-6]+bias
                d=softmax(h,axis=1)-onehot
                diff=coef[:-6]-prior
                cost=(logsumexp(h,axis=1)-h[np.arange(len(a)),y[a]]).sum()+80*(diff@diff)+2*(bias@bias)
                return cost,np.r_[np.einsum('nc,ncf->f',d,u)+160*diff,d.sum(0)+4*bias]
            opt=minimize(objective,np.r_[prior,np.zeros(6)],jac=True,method='L-BFGS-B',options={'maxiter':600,'ftol':1e-9})
            assert opt.success,opt.message
            p=softmax(design[b]@opt.x[:-6]+opt.x[-6:],axis=1)
            return stable,.7*stable+.3*p
        if kind in ('percentile','joint_ranks'):
            # Compare each model's score to its own empirical training-fold distribution.
            # This reduces dependence on the numerical range of underlying logits.
            opinion=(all_blocks-all_blocks.max(2,keepdims=True)).reshape(len(x),-1)
            ranks=np.empty_like(opinion)
            for j,col in enumerate(opinion.T):
                values=np.sort(col[a])
                mid=(np.searchsorted(values,col,'left')+np.searchsorted(values,col,'right'))/2
                ranks[:,j]=ndtri((mid+.5)/(len(values)+1))
            if kind=='joint_ranks':
                joined=np.column_stack([old,2*ranks])
                model=LogisticRegression(C=.01,max_iter=3000).fit(joined[a],y[a])
                return stable,(stable+model.predict_proba(joined[b]))/2
            model=LogisticRegression(C=.03,max_iter=3000).fit(ranks[a],y[a])
            return stable,.7*stable+.3*model.predict_proba(ranks[b])
        if kind=='family':
            symmetric=paired(variants)
            return stable,(stable+symmetric)/2
        # Model the shape of the cloud of expert votes for each topic in a shared space.
        centered=all_blocks-all_blocks.mean(2,keepdims=True)
        opinion=centered.reshape(len(x),-1)
        pca=PCA(n_components=12,whiten=True,svd_solver='full').fit(opinion[a])
        train_z=pca.transform(opinion[a])
        test_z=pca.transform(opinion[b])
        logits=[]
        for label in range(6):
            points=train_z[y[a]==label]
            estimator=LedoitWolf().fit(points)
            cov=.8*estimator.covariance_+.2*np.eye(points.shape[1])
            diff=test_z-estimator.location_
            distance=np.sum(np.linalg.solve(cov,diff.T).T*diff,axis=1)
            # A multivariate t likelihood limits the influence of extreme expert scores.
            likelihood=-.5*np.linalg.slogdet(cov)[1]-10*np.log1p(distance/8)
            logits.append(likelihood+np.log(len(points)/len(a)))
        correction=softmax(np.column_stack(logits),axis=1)
        return stable,.85*stable+.15*correction
    seq=np.argsort(train.id.to_numpy())
    folds={'id_blocks':[(seq[a],seq[b]) for a,b in KFold(5).split(seq)]}
    folds.update({str(k):StratifiedKFold(5,shuffle=True,random_state=k).split(train,y) for k in ([73,1579,6431] if kind=='joint_ranks' else [0,2371,9679])})
    folds['rubrics']=StratifiedGroupKFold(5,shuffle=True,random_state=93).split(train,y,train.rubrics.fillna(''))
    rows={}
    for name,splits in folds.items():
        hits=np.zeros(2)
        for a,b in splits:
            for i,p in enumerate(predict(a,b)): hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[name]=(hits/n).tolist();print(name,rows[name],flush=True)
    gains=np.diff(list(rows.values()),axis=1).ravel()
    accept=bool(gains.mean()>=.00075 and gains[0]>=0 and gains[-1]>=0 and np.median(gains)>0)
    if accept:
        base,new=predict(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(base.argmax(1),pd.read_csv(OUT/'task10_stable.csv').set_index('id').loc[test.id].topic)
        save(10,kind,sample,test,new.argmax(1))
    (OUT/f'{kind}_cv.json').write_text(json.dumps(dict(cv=rows,accepted=accept),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=('family','elliptical','percentile','joint_ranks','spline_pool'),nargs='?',default='family')
    main(parser.parse_args().kind)
