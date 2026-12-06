from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs,finish
import numpy as np
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def features(df,categories):
    cont=np.column_stack([np.log(df.text_len),np.log1p(df.days_after_purchase),np.log1p(df.reviewer_age_days),df.reviewer_5star_share/100])
    cats=np.column_stack([df.rating-1,df.n_photos.clip(upper=7),df.verified_purchase,df.reviewer_reviews.clip(upper=30)-1,df.similar_reviews.clip(upper=12),df.has_link,df.hour,
                          df.category.map({v:i for i,v in enumerate(categories)})])
    return cont,cats.astype(int)

def mixture(a,b,K,return_state=False):
    categories=sorted(a.category.unique())
    u,c=features(a,categories);v,d=features(b,categories)
    scale=StandardScaler(); u=scale.fit_transform(u);v=scale.transform(v)
    y=a.fake.to_numpy()
    annot=a.annotator_id.astype('category').cat.codes.to_numpy(dtype=int)
    corr=a.groupby('annotator_id').apply(lambda g:g.fake.corr(g.reviewer_reviews),include_groups=False)
    reliability=a.annotator_id.map(corr).to_numpy()
    initial=np.where(reliability<0,1-y,y)
    initial=np.where(abs(reliability)>.12,.1+.8*initial,.5)
    # K компонентов на класс; при инициализации распределение делится по активности пользователя.
    indices=np.argsort(np.argsort(a.reviewer_reviews.to_numpy()+.1*u[:,1]))/len(a)
    splits=np.exp(-8*(indices[:,None]-(.5+np.arange(K))/K)**2)
    splits/=splits.sum(1,keepdims=True)
    weights=np.column_stack([splits*(1-initial[:,None]),splits*initial[:,None]])
    sizes=[5,8,2,30,13,2,24,6]
    for iteration in range(100):
        mass=weights.sum(0)
        loc=weights.T@u/mass[:,None]
        def density(x,disc):
            result=np.empty((len(x),2*K))
            for k in range(2*K):
                dx=u-loc[k]
                cov=(dx.T*weights[:,k])@dx/mass[k]+np.eye(u.shape[1])*.025
                dev=x-loc[k]
                result[:,k]=np.log(mass[k]/len(u))-.5*np.linalg.slogdet(cov)[1]-.5*np.einsum('ij,jk,ik->i',dev,np.linalg.inv(cov),dev)
                for j,n in enumerate(sizes):
                    freqs=np.bincount(c[:,j],weights=weights[:,k],minlength=n)+1.5
                    result[:,k]+=np.log(freqs/freqs.sum())[disc[:,j]]
            return result
        score=density(u,c)
        pos=weights[:,K:].sum(1)
        for g in np.unique(annot):
            use=annot==g
            for k,w in [(0,1-pos),(K,pos)]:
                prob=(1+np.dot(y[use],w[use]))/(2+w[use].sum())
                score[use,k:k+K]+=np.log(np.where(y[use],prob,1-prob))[:,None]
        update=np.exp(score-logsumexp(score,axis=1,keepdims=True))
        delta=np.max(abs(update-weights))
        weights=update
        if delta<2e-5: break
    if return_state:
        covariances=[]
        probabilities=[]
        for k in range(2*K):
            dx=u-loc[k]
            covariances.append((dx.T*weights[:,k])@dx/mass[k]+np.eye(u.shape[1])*.025)
            counts=[np.bincount(c[:,j],weights=weights[:,k],minlength=n)+1.5 for j,n in enumerate(sizes)]
            probabilities.append([freq/freq.sum() for freq in counts])
        return dict(K=K,scale=scale,loc=loc,covariances=covariances,probabilities=probabilities,
                    priors=mass/len(u),categories=sorted(a.category.unique()),
                    annotator_names=sorted(a.annotator_id.unique()),
                    annotator_p_positive=[[(1+np.dot(y[annot==g],w[annot==g]))/(2+w[annot==g].sum())
                                           for w in [1-weights[:,K:].sum(1),weights[:,K:].sum(1)]]
                                          for g in np.unique(annot)])
    score=density(v,d)
    return logsumexp(score[:,K:],axis=1)-logsumexp(score[:,:K],axis=1)

if __name__=='__main__':
    train,test,sample=inputs(5)
    scores={f'mixture {k}':[] for k in (1,2,3)}
    baseline=json.loads((Path(__file__).resolve().parents[3]/'outbox/C_5_v1.json').read_text())['fold_scores']['latent class EM']
    scores={'v1':baseline,**scores}
    for tr,va in StratifiedKFold(4,shuffle=True,random_state=17).split(train,train.annotator_id+train.fake.astype(str)):
        a,b=train.iloc[tr],train.iloc[va]
        corr=a.groupby('annotator_id').apply(lambda g:g.fake.corr(g.reviewer_reviews),include_groups=False)
        use=b.annotator_id.map(corr)>.12
        for k in (1,2,3):
            s=mixture(a,b,k)
            scores[f'mixture {k}'].append(roc_auc_score(b.fake[use],s[use]))
        print(scores,flush=True)
    name=max(scores,key=lambda k:np.mean(scores[k]))
    if name!='v1' and sum(i>j for i,j in zip(scores[name],baseline))>=3:
        from scipy.special import expit
        p=expit(mixture(train,test,int(name[-1])))
        finish(5,sample,test,p,'ROC-AUC',scores,name,'Четыре фолда как у v1. Смесь скрытых профилей внутри каждого класса с общей моделью ошибок каждого стажёра. По непрерывным характеристикам используется совместное нормальное распределение после логарифмирования.',version='v2')
