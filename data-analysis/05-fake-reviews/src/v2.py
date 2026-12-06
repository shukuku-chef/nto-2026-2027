from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs,finish
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler,PolynomialFeatures

train,test,sample=inputs(5)
def design(a,b):
    def basis(df):
        cols=['text_len','days_after_purchase','reviewer_reviews','reviewer_age_days','similar_reviews','n_photos']
        logs=np.log1p(df[cols].to_numpy())
        time=2*np.pi*df.hour/24
        continuous=np.column_stack([logs,df.reviewer_5star_share/100,df.rating/5,df.verified_purchase,df.has_link,np.cos(time),np.sin(time)])
        discrete=np.column_stack([*(df.rating==i for i in range(1,5)),*(df.hour==i for i in range(24)),*(df.category==cat for cat in sorted(a.category.unique()))])
        return continuous,discrete
    u,c=basis(a);v,d=basis(b)
    scale=StandardScaler()
    u=scale.fit_transform(u);v=scale.transform(v)
    poly=PolynomialFeatures(2,include_bias=False)
    return np.column_stack([np.ones(len(u)),poly.fit_transform(u),c]),np.column_stack([np.ones(len(v)),poly.transform(v),d])
def predict(a,b):
    x,v=design(a,b)
    y=a.fake.to_numpy(); g=a.annotator_id.astype('category').cat.codes.to_numpy()
    n=x.shape[1]; groups=int(g.max())+1
    corr=a.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False).to_numpy()
    init=np.r_[np.zeros(n),logit(np.clip(.5-corr,.02,.98)),logit(np.clip(.5+corr,.02,.98))]
    def fit(penalty):
        def loss(theta):
            w=theta[:n]
            fp=expit(theta[n:n+groups]); tp=expit(theta[n+groups:])
            z=expit(x@w); delta=tp[g]-fp[g]
            prob=np.clip(fp[g]+delta*z,1e-10,1-1e-10)
            residual=(prob-y)/(prob*(1-prob))
            gradw=x.T@(residual*delta*z*(1-z))+penalty*w
            gradfp=np.bincount(g,weights=residual*(1-z))*fp*(1-fp)
            gradtp=np.bincount(g,weights=residual*z)*tp*(1-tp)
            # Слабый бета-приор удерживает оценки стажёров вдали от точных нулей и единиц.
            loss_value=-np.where(y,np.log(prob),np.log1p(-prob)).sum()+penalty*.5*(w@w)
            loss_value-=np.sum(np.log(fp*(1-fp))+np.log(tp*(1-tp)))
            return loss_value,np.r_[gradw,gradfp+2*fp-1,gradtp+2*tp-1]
        opt=minimize(loss,init,jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-10})
        return v@opt.x[:n]
    return [fit(2.),fit(12.)]

def validation(seed):
    scores={'conditional latent logistic (2)':[],'conditional latent logistic (12)':[]}
    for tr,va in StratifiedKFold(4,shuffle=True,random_state=seed).split(train,train.annotator_id+train.fake.astype(str)):
        a,b=train.iloc[tr],train.iloc[va]
        corr=a.groupby('annotator_id').apply(lambda g:g.fake.corr(g.reviewer_reviews),include_groups=False)
        use=b.annotator_id.map(corr)>.12
        for name,p in zip(scores,predict(a,b)):
            scores[name].append(roc_auc_score(b.fake[use],p[use]))
    return scores
if __name__=='__main__':
    import json
    scores=validation(17)
    baseline=json.loads((Path(__file__).resolve().parents[3]/'outbox/C_5_v1.json').read_text())['fold_scores']['latent class EM']
    scores={'v1':baseline,**scores}
    print(scores,flush=True)
    name=max(scores,key=lambda k:np.mean(scores[k]))
    if name!='v1' and sum(i>j for i,j in zip(scores[name],scores['v1']))>=3:
        pred=expit(predict(train,test)[list(scores).index(name)-1])
        finish(5,sample,test,pred,'ROC-AUC',scores,name,'Те же четыре фолда и метки стажёров, что у v1. Оптимизируется вероятность наблюдаемого ответа как смесь двух состояний скрытой истинной метки с индивидуальными вероятностями ошибок.',version='v2')
