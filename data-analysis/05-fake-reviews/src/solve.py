from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs, finish
import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

train,test,sample=inputs(5)
columns=train.columns.difference(['annotator_id','fake','id','category'])
def models(tr, va):
    x=tr[columns].to_numpy()
    v=va[columns].to_numpy()
    y=tr.fake.to_numpy()
    base=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,random_state=17).fit(x,y)
    # По направлению зависимости меток от числа отзывов оцениваем ориентацию разметчика.
    corr=tr.groupby('annotator_id').apply(lambda g:g.fake.corr(g.reviewer_reviews), include_groups=False)
    reliability=tr.annotator_id.map(corr).to_numpy()
    adjusted=np.where(reliability<0,1-y,y)
    bins=KBinsDiscretizer(n_bins=24,encode='ordinal',strategy='quantile',quantile_method='linear')
    a=bins.fit_transform(x).astype(int)
    b=bins.transform(v).astype(int)
    active=np.abs(reliability)>.12
    annot=tr.annotator_id.astype('category').cat.codes.to_numpy()
    post=np.where(active,.1+.8*adjusted,.5)
    for _ in range(30):
        train_score=np.full(len(x),logit(post.mean()))
        val_score=np.full(len(v),logit(post.mean()))
        for j in range(a.shape[1]):
            n=int(bins.n_bins_[j])
            pos=np.bincount(a[:,j],weights=post,minlength=n)+1
            neg=np.bincount(a[:,j],weights=1-post,minlength=n)+1
            ratio=np.log((pos/pos.sum())/(neg/neg.sum()))
            train_score+=ratio[a[:,j]]
            val_score+=ratio[b[:,j]]
        for group in np.unique(annot):
            mask=annot==group
            sensitivity=(1+(post[mask]*y[mask]).sum())/(2+post[mask].sum())
            fpr=(1+((1-post[mask])*y[mask]).sum())/(2+(1-post[mask]).sum())
            train_score[mask]+=np.where(y[mask],np.log(sensitivity/fpr),np.log((1-sensitivity)/(1-fpr)))
        post=expit(train_score)
    return base.predict_proba(v)[:,1],expit(val_score)

if __name__=='__main__':
    scores={'histogram boosting':[],'latent class EM':[]}
    for tr,va in StratifiedKFold(4,shuffle=True,random_state=17).split(train,train.annotator_id+train.fake.astype(str)):
        fit,valid=train.iloc[tr],train.iloc[va]
        # Один и тот же прокси для сравнения обеих моделей. Правило выбора аннотаторов обучено внутри фолда.
        corr=fit.groupby('annotator_id').apply(lambda g:g.fake.corr(g.reviewer_reviews),include_groups=False)
        use=valid.annotator_id.map(corr)>.12
        for name,p in zip(scores,models(fit,valid)):
            scores[name].append(roc_auc_score(valid.fake[use],p[use]))
    name=max(scores,key=lambda k:np.mean(scores[k]))
    pred=models(train,test)[list(scores).index(name)]
    finish(5,sample,test,pred,'ROC-AUC',scores,name,'4 стратифицированных фолда по паре разметчик/метка, seed 17. Оценка на исходных метках согласованной группы стажёров с корреляцией метки и числа отзывов выше 0,12 на обучающей части. Это прокси для скрытой старшей разметки.')
