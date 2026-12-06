from pathlib import Path
import sys,json,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs,finish
from base_features import clean,features
import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score


cues=[
    r'реклам[а-я]*|erid|токен|инн|огрн|самозанят',r'ип\s+[а-я]|ооо\s|пао\s|ао\s',
    r'перей[дт]|жми|нажми|клика|ссылк|t\.me|https?://',r'куп[иь]|покуп|заказ|брони|заброни|оплат',
    r'промокод|скидк|акци[яиюе]|рассроч|кэшб[еэ]к|выгод|розыгрыш|разыгр|бонус',
    r'запис[а-я]*|узна[йть]|забира[йть]|получ[иьа]|скача[йть]|переход[иь]|успе[йть]',
    r'курс[а-я]*|вебинар|марафон|интенсив|обучени|эксперт|бесплатн',r'партн[её]р|поддержк[аеой]|совместно',
    r'рубл|₽|\$|\d[.,]?\d*\s?%|\d[\d ]{2,}\s?[р₽]',r'\b(?:все|только|каждо[гйм]|уже)\s',
    r'приглаша[еюй]|сам[а-я]*\s+лучш|не\s+пропуст|присоединя|старт|участи[ея]',
    r'подпиш|подписыва|подписк|приложени|подробност|контакт|доставк|магазин',
    r'розыгрыш|конкурс|подар[а-я]*|подарок',r'телеграм|телеграмм|канал',r'адрес|телефон|звоните|звонок',
    r'clck\.ru|vk\.cc|bit\.ly|taplink|tilda|utm_|away\.php|t\.me/\+',
    r'поддержите|рассказыв[ае]|читайте|смотрите|репортаж|новост|сообщ[аи]|суд[ае]|задержан',
    r'[A-Za-z]{3,}',r'[#@]\w+',r'\d+[:.]\d\d',r'📍|🛒|🎁|👉|👇|🔥|✅|📌|🔗|💥|📲'
]
def markers(df):
    s=df.text.fillna('').str.lower()
    f=[np.log1p(s.str.count(p)) for p in cues]
    for t in [s.str[:130],s.str[-150:]]:
        f.extend(np.log1p(t.str.count(p)) for p in cues[:8])
    raw=df.text.fillna('')
    f.extend([np.log1p(s.str.len()),np.log1p(s.str.count('!')),np.log1p(s.str.count(r'\?')),np.log1p(raw.str.count(r'[А-ЯЁ]{2,}')),
              np.log1p(s.str.count(r'\b\d+\b')),np.log1p(s.str.count(r'[^\w\s,.!?—–-]'))])
    return np.column_stack(f)
def rank(a):
    return rankdata(a)/(len(a)+1)
def models(a,b,return_state=False):
    vectorizers=[]
    linear=[]
    ta=a.text.fillna('').map(clean);tb=b.text.fillna('').map(clean)
    def tf(**kw):
        vec=TfidfVectorizer(sublinear_tf=True,dtype=np.float32,**kw)
        vectorizers.append(vec)
        return vec.fit_transform(ta),vec.transform(tb)
    w,wv=tf(ngram_range=(1,2),min_df=2,max_features=90000)
    c,cv=tf(ngram_range=(3,5),analyzer='char',min_df=3,max_features=100000)
    x=hstack([w,c],format='csr');v=hstack([wv,cv],format='csr')
    def score(x,v,weight=5.):
        learner=LogisticRegression(C=weight,max_iter=500,solver='liblinear',random_state=7).fit(x,a.is_ad)
        linear.append(learner)
        return learner.decision_function(v)
    enc=OneHotEncoder(handle_unknown='ignore')
    ids=enc.fit_transform(a[['channel','channel_category']]);idv=enc.transform(b[['channel','channel_category']])
    sc=StandardScaler(); num=csr_matrix(sc.fit_transform(features(a))*.27);nv=csr_matrix(sc.transform(features(b))*.27)
    base=rank(score(hstack([x,ids*.22,num]),hstack([v,idv*.22,nv])))
    pure=rank(score(x,v))
    f=markers(a);fv=markers(b)
    tree=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=12,min_samples_leaf=20,l2_regularization=3,random_state=7).fit(f,a.is_ad)
    nonlinear=rank(tree.predict_proba(fv)[:,1])
    counts=x.sign()
    p=np.asarray(counts[a.is_ad.to_numpy()==1].sum(0)).ravel()
    n=np.asarray(counts[a.is_ad.to_numpy()==0].sum(0)).ravel()
    ratio=np.log((2+p)/(2*len(p)+p.sum()))-np.log((2+n)/(2*len(n)+n.sum()))
    relevance=np.abs(ratio).astype(np.float32)+.35
    nb=rank(score(x.multiply(relevance),v.multiply(relevance),3))
    if return_state:
        return dict(vectorizers=vectorizers,linear=linear,encoder=enc,scaler=sc,tree=tree,relevance=relevance)
    return {'v1':base,'text only':pure,'tree markers':nonlinear,'NB text':nb,
            'rank ensemble':.40*base+.22*pure+.23*nb+.15*nonlinear,
            'rank ensemble without metadata':.4*pure+.40*nb+.2*nonlinear}
if __name__=='__main__':
    train,test,sample=inputs(9)
    group=train.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
    times=pd.to_datetime(train.date)
    plans={'original':StratifiedGroupKFold(3,shuffle=True,random_state=54).split(train,train.is_ad,group),
           'channels':StratifiedGroupKFold(4,shuffle=True,random_state=42).split(train,train.is_ad,train.channel),
           'time':[(np.flatnonzero(times<left),np.flatnonzero((times>=left)&(times<right))) for left,right in [('2024-03-01','2024-05-01'),('2024-05-01','2024-06-15'),('2024-06-15','2024-08-01')]]}
    audits={}
    for mode,folds in plans.items():
        scores={}
        for tr,va in folds:
            for name,p in models(train.iloc[tr],train.iloc[va]).items():
                scores.setdefault(name,[]).append(roc_auc_score(train.is_ad.iloc[va],p))
            print(mode,{k:np.mean(v) for k,v in scores.items()},flush=True)
        audits[mode]=scores
    path=Path(__file__).resolve().parent
    (path/'shift_audit.json').write_text(json.dumps(audits,indent=2))
    candidates=['rank ensemble','rank ensemble without metadata','NB text']
    viable=[c for c in candidates if all(np.mean(s[c])>np.mean(s['v1']) for s in audits.values())]
    if viable:
        best=max(viable,key=lambda c:np.mean([np.mean(s[c]) for s in audits.values()]))
        p=models(train,test)[best]
        finish(9,sample,test,p,'ROC-AUC',audits['original'],best,'Исходные фолды v1 и дополнительные проверки по отложенным каналам и поздним датам. Подробности в shift_audit.json. Все проверки используют только размеченный train.',version='v2')
