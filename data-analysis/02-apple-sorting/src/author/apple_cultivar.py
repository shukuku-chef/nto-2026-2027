"""Allow cultivar-specific maturity slopes with partial pooling around the counts model."""
from numpy.polynomial.hermite import hermgauss
from scipy.special import softmax, expit, gammaln
from sklearn.linear_model import PoissonRegressor
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from apple_counts import matrices, posterior, inputs, OUT, save

def main(kind):
    train,test,sample=inputs(2)
    frame=pd.concat([train.drop(columns='spoiled'),test],ignore_index=True)
    y=train.spoiled.to_numpy()
    n=len(y)
    days=train.storage_days
    cold=(train.temperature<=6)&(days>=test.storage_days.min())
    cell=frame.variety+'_'+(frame.storage_days//10).astype(str)
    ratios=cell[n:].value_counts(normalize=True)/cell[:n][cold].value_counts(normalize=True)
    weights=cell[:n].map(ratios).fillna(0)
    varieties=pd.get_dummies(frame.variety,dtype=float).to_numpy()
    splits={str(seed):StratifiedKFold(5,shuffle=True,random_state=seed).split(train,y) for seed in (1723,2011,9871)}
    splits['day']=GroupKFold(5).split(train,y,days)
    tests=[]; rows={}
    for name,folds in splits.items():
        oof=np.empty((n,3))
        for a,b in folds:
            x,z,_=matrices(frame,a)
            latent=posterior(z,frame.spots.to_numpy(),a)
            latent=.5*StandardScaler().fit(latent[a]).transform(latent)
            signals=np.column_stack([z[:,[0,3,4,5]],latent])
            cultivar=varieties-varieties[a].mean(0)
            interactions=(cultivar[:,:,None]*signals[:,None,:]).reshape(len(frame),-1)
            if kind=='thermal_bins':
                # Flexible temperature intercepts absorb differences between historical stores.
                # At inference the same reference bin is used for every apple.
                edges=np.quantile(frame.temperature.to_numpy()[a],np.arange(.1,1,.1))
                bin_index=np.searchsorted(edges,frame.temperature.to_numpy())
                interactions=np.eye(len(edges)+1)[bin_index]
            if kind=='density':
                # Specific mass at a fixed diameter, normalized for cultivar and storage age.
                log_density=np.log(frame.mass_g.to_numpy())-3*np.log(frame.diameter_mm.to_numpy())
                design=np.column_stack([varieties,frame.storage_days])
                coef=np.linalg.lstsq(design[a],log_density[a],rcond=None)[0]
                residual=log_density-design@coef
                residual=(residual-residual[a].mean())/residual[a].std()
                interactions=np.column_stack([residual**2,np.abs(residual),residual*z[:,3],residual*latent[:,0]])
            if kind=='count_evidence':
                # Conditional likelihood of observing these spots in spoiled and sound fruit.
                controls=np.delete(z,[6,-3,-1],axis=1)
                count=frame.spots.to_numpy()
                likelihood=[]
                for label in (0,1):
                    ix=a[y[a]==label]
                    mu=PoissonRegressor(alpha=.1,max_iter=500).fit(controls[ix],count[ix]).predict(controls).clip(.04,100.)
                    phi=max(.02,np.sum((count[ix]-mu[ix])**2-mu[ix])/np.sum(mu[ix]**2))
                    shape=1/phi
                    likelihood.append(gammaln(count+shape)-gammaln(shape)+shape*np.log(shape/(mu+shape))+count*np.log(mu/(mu+shape)))
                ratio=likelihood[1]-likelihood[0]
                interactions=StandardScaler().fit(ratio[a,None]).transform(ratio[:,None])
            if kind=='lognormal':
                controls=np.delete(z,[6,-3,-1],axis=1)
                count=frame.spots.to_numpy()
                mu=PoissonRegressor(alpha=.02,max_iter=500).fit(controls[a],count[a]).predict(controls).clip(.04,100.)
                phi=max(.02,np.sum((count[a]-mu[a])**2-mu[a])/np.sum(mu[a]**2))
                variance=np.log1p(phi)
                nodes,masses=hermgauss(48)
                log_rate=np.log(mu[:,None])-.5*variance+np.sqrt(2*variance)*nodes
                rate=np.exp(log_rate)
                prob=softmax(np.log(masses)+count[:,None]*log_rate-rate,axis=1)
                alt=np.column_stack([(prob*rate).sum(1),(prob*log_rate).sum(1)])
                alt=.5*StandardScaler().fit(alt[a]).transform(alt)
            predictions=[]
            for strength in (0,.025,.075):
                predictors=np.column_stack([x,latent,strength*interactions])
                inference=np.column_stack([z,latent,strength*interactions])
                if kind=='thermal_bins':
                    hot=10*strength*interactions
                    reference=np.tile(hot[np.argmin(abs(frame.temperature.to_numpy()-4))],(len(frame),1))
                    predictors=np.column_stack([x,latent,hot])
                    inference=np.column_stack([z,latent,reference])
                if kind=='lognormal':
                    fraction=strength/.075
                    mixed=(1-fraction)*latent+fraction*alt
                    predictors=np.column_stack([x,mixed])
                    inference=np.column_stack([z,mixed])
                model=LogisticRegression(C=1,max_iter=1500).fit(predictors[a],y[a])
                prediction=model.predict_proba(inference)[:,1]
                if kind=='quadratic':
                    # Estimate class-conditional means and covariance in cold storage.
                    # Share covariance across classes with strong shrinkage.
                    predictors=np.column_stack([x,latent])
                    inference=np.column_stack([z,latent])
                    base=LogisticRegression(C=1,max_iter=1500).fit(predictors[a],y[a])
                    cols=[0,3,4,5,6,-4,-2,-1]
                    measurements=inference[:,cols]
                    ix=a[cold.to_numpy()[a]]
                    pooled=np.cov(measurements[ix].T)
                    score=[]
                    for label in (0,1):
                        values=measurements[ix[y[ix]==label]]
                        cov=.75*pooled+.25*np.cov(values.T)+.08*np.eye(len(cols))
                        centered=measurements-values.mean(0)
                        dist=(centered*np.linalg.solve(cov,centered.T).T).sum(1)
                        score.append(-.5*(dist+np.linalg.slogdet(cov)[1])+np.log(len(values)/len(ix)))
                    delta=score[1]-score[0]
                    prediction=expit((1-strength)*base.decision_function(inference)+strength*delta)
                predictions.append(prediction)
            p=np.column_stack(predictions)
            oof[b]=p[b]; tests.append(p[n:])
        rows[name]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=weights[cold])] for p in oof.T]
    scores=np.array(list(rows.values()))
    best=int(scores[0,:,1].argmax())
    gains=scores[1:,best]-scores[1:,0]
    accept=bool(best and (gains[:,1]>.0002).all() and (gains[:,0]>0).all())
    if accept: save(2,kind,sample,test,np.mean(tests,axis=0)[:,best])
    report=dict(cv=rows,best=best,accepted=accept)
    (OUT/f'{kind}_cv.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=('cultivar','density','lognormal','quadratic','thermal_bins','count_evidence'),nargs='?',default='cultivar')
    main(parser.parse_args().kind)
