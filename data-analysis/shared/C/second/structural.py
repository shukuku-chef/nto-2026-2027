"""Partial-label model with separate advertising and marking probabilities."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,re,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'top2'))
from ad9 import old,numeric,rank
from release_models import train as fit_v3,predict as predict_v3
import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix,vstack
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,normalize

INTENTS=[
 r'куп[иь]|доставк|оформ[иь]|заказ[аы]?|магазин|рассрочк|распродаж|промокод|скидк|кешб[еэ]к',
 r'запиш|запис[ьи]|регистрац|зарегистри|вебинар|курс[аы]?|мастер-класс|участ[ив]|онлайн-школ',
 r'билет|вход\s|приглаша[ею]|концерт|фестиваль|выставк|заброни|афиш[аеуы]|мероприятие',
 r'подписыва|подпиш|канал[аеуы]?|подборк|телеграм|переходи|читайте|смотрите',
 r'партн[её]р|при поддержке|совместно|представил|компания|бренд|активир|презентовал|сервис',
 r'рубл|\d+\s*(?:₽|р\.|тыс)|стоимость|\bцен[ауы]|тариф|деньг|плат[иа]',
 r'приз[аы]?|подар[а-я]*|розыгрыш|бонус|конкурс|выигра[йть]|получ[иьа]',
 r'бесплатн|успей|только\s+до|перв[а-я]+\s+заказ|специальн[а-я]+\s+предложен',
 r'звон[иь]|телефон|адрес|улиц|пишите|контакт|подробност|по\s+ссылке|на\s+сайте',
 r'суд[еа]|полици|прокуратур|губернатор|власти|сообщил|погиб|авари|инцидент',
]
INTENTS=[re.compile(p,re.I) for p in INTENTS]
LEGAL=re.compile(r'\b(?:erid|огрн|инн|рекламодатель)\b\s*[:=№#]?\s*(?:[a-zа-я0-9._-]+)?|\bна правах рекламы\b|\bреклама\b',re.I)
URL=re.compile(r'(?:https?://|www\.)[^\s]+',re.I)
def words(s):
    s=URL.sub(' ссылка ',LEGAL.sub(' ',str(s).lower().replace('ё','е')))
    return ' '.join(t[:6] if t[0].isalpha() else t for t in re.findall(r'[а-яa-z]+|₽|%|!',s))
def signals(frame):
    rows=[]
    for s in frame.text.fillna('').astype(str):
        t=s.lower().replace('ё','е')
        allc=np.array([len(p.findall(t)) for p in INTENTS],float)
        tail=np.array([len(p.findall(t[-180:])) for p in INTENTS],float)
        pair=[min(1,allc[i])*min(1,allc[j]) for i in [0,1,2,3,4,6] for j in [5,7,8]]
        rows.append(np.r_[np.log1p(allc),np.log1p(tail),pair,np.log1p(len(t)),np.log1p(t.count('!')),np.log1p(t.count('?'))])
    return np.array(rows,dtype='float32')
def source_dict(frame):
    rows=[]
    for r in frame.itertuples():
        s=str(r.text).lower()
        # Source identity, period and administrative cues are allowed only on the observation side.
        quarter=str(pd.Period(r.date,freq='Q'));month=str(r.date)[:7]
        fmt=(bool(LEGAL.search(s)),bool(URL.search(s)),bool('@' in s),bool('#' in s))
        d={'bias':1.,'channel='+r.channel:1.,'category='+r.channel_category:1.,'month='+month:.7,
           'quarter='+quarter:.4,'channelQuarter='+r.channel+'_'+quarter:.7}
        for j,k in enumerate(fmt):
            if k:d['fmt'+str(j)]=1.;d['categoryFmt'+str(j)+r.channel_category]=.6
        rows.append(d)
    return rows
def semantic_features(a,b=None,state=None):
    if state is None:
        w=TfidfVectorizer(min_df=2,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32,max_features=70000)
        c=TfidfVectorizer(min_df=3,analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,dtype=np.float32,max_features=75000)
        text=a.text.fillna('').map(words)
        w.fit(text);c.fit(text);sc=StandardScaler().fit(signals(a));state={'word':w,'char':c,'scaler':sc}
    frame=a if b is None else b
    text=frame.text.fillna('').map(words)
    x=hstack([state['word'].transform(text),state['char'].transform(text),
              csr_matrix(np.clip(state['scaler'].transform(signals(frame)),-5,5)*.24),
              csr_matrix(np.ones((len(frame),1),dtype=np.float32))],format='csr')
    return x,state
def fit_pu(a):
    x,sem=semantic_features(a)
    enc=DictVectorizer();z=enc.fit_transform(source_dict(a)).tocsr()
    y=a.is_ad.to_numpy(dtype=float)
    # First get a stable text-only positive score. The source branch starts from high marking propensity.
    warm=LogisticRegression(C=2.5,fit_intercept=False,solver='liblinear',max_iter=500).fit(x,y)
    w=warm.coef_[0].copy();u=np.zeros(z.shape[1])
    u[enc.vocabulary_['bias']]=logit((.76-.20)/.78)
    target=u.copy()
    # Alternate updates: exact gradient of P(observed=1)=P(ad|text)*P(mark|ad,source).
    # Damped, penalized source updates reduce non-identifiability of the product.
    for _ in range(7):
        e=.20+.78*expit(z@u)
        p=expit(x@w)
        posterior=np.where(y==1,1,p*(1-e)/(1-p*e))
        xx=vstack([x,x],format='csr')
        yy=np.r_[np.ones(len(y)),np.zeros(len(y))]
        weights=np.r_[posterior,1-posterior]
        reg=LogisticRegression(C=3.,fit_intercept=False,solver='liblinear',max_iter=400)
        reg.fit(xx,yy,sample_weight=weights);w=reg.coef_[0]
        def objective(v):
            s=expit(z@v);prop=.20+.78*s;pen=v-target
            loss=-np.sum(y*np.log(prop)+(posterior-y)*np.log1p(-prop))+.85*np.dot(pen,pen)
            grad=z.T@((posterior*prop-y)/(prop*(1-prop))*.78*s*(1-s))+1.7*pen
            return loss,grad
        fitted=minimize(objective,u,jac=True,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-8})
        u=.15*u+.85*fitted.x
    return dict(sem=sem,enc=enc,w=w,u=u)
def score_pu(model,q):
    x,_=semantic_features(q,state=model['sem']);z=model['enc'].transform(source_dict(q))
    return expit(x@model['w']),.20+.78*expit(z@model['u'])
def combine(v3,p,e):
    # The previously marked head of the ranking stays important. Missingness can raise a text
    # without letting its channel alone create positive evidence.
    possible_missing=np.clip(p*(1-e)/(1-p*e),0,1)
    return .60*rank(v3)+.27*rank(p)+.13*rank(possible_missing)
