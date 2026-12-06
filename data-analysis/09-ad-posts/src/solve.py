from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs, finish
import re
import numpy as np
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import roc_auc_score

train,test,sample=inputs(9)
def clean(value):
    s=str(value).lower().replace('ё','е')
    return s[:1800]+' '+s[-900:] if len(s)>2800 else s

def features(df):
    s=df.text.fillna('').str.lower()
    patterns=[r'https?://',r't\.me/',r'скидк|промокод|акци[яию]|распродаж',r'купить|заказать|заказывай|приобрет',r'подписывай|подпишись|переходите|переходи|по ссылке',r'оформить|бесплатн|регистриру|записывай|успей',r'рубл|руб\b|₽|цена|стоимость',r'\d+%',r'инн|ооо|рекламодатель|erid|партнерск',r'адрес|телефон|доставка',r'!',r'\?',r'@\w+',r'#\w+']
    return np.column_stack([np.log1p(s.str.len()),np.log1p(df.views),np.log1p(df.views/df.channel_subscribers.clip(lower=1))]+[np.log1p(s.str.count(p)) for p in patterns])
def models(a,b):
    ta=a.text.fillna('').map(clean); tb=b.text.fillna('').map(clean)
    def tf(**kw):
        vec=TfidfVectorizer(sublinear_tf=True,dtype=np.float32,**kw)
        return vec.fit_transform(ta),vec.transform(tb)
    word,wv=tf(ngram_range=(1,2),min_df=2,max_features=90000)
    def score(x,v):
        return LogisticRegression(C=5,max_iter=500,solver='liblinear',random_state=7).fit(x,a.is_ad).decision_function(v)
    base=score(word,wv)
    char,cv=tf(ngram_range=(3,5),analyzer='char',min_df=3,max_features=100000)
    enc=OneHotEncoder(handle_unknown='ignore')
    channel=enc.fit_transform(a[['channel','channel_category']]); chv=enc.transform(b[['channel','channel_category']])
    scaler=StandardScaler()
    numeric=csr_matrix(scaler.fit_transform(features(a))*.27); nv=csr_matrix(scaler.transform(features(b))*.27)
    rich=score(hstack([word,char,channel*.22,numeric]),hstack([wv,cv,chv*.22,nv]))
    return base,rich
scores={'word TF-IDF':[],'text and advertising features':[]}
group=train.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=54).split(train,train.is_ad,group):
    for name,p in zip(scores,models(train.iloc[tr],train.iloc[va])):
        scores[name].append(roc_auc_score(train.is_ad.iloc[va],p))
name=max(scores,key=lambda k:np.mean(scores[k]))
pred=expit(models(train,test)[list(scores).index(name)])
finish(9,sample,test,pred,'ROC-AUC',scores,name,'3 стратифицированных фолда с группировкой одинаковых нормализованных текстов, seed 54. Метрика оценивает исходную рекламную маркировку. На скрытом тесте также размечена реклама без маркировки.')
