from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs,finish
from topics_features import numbers,patterns
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression

train,test,sample=inputs(10)
def group(df):
    return df.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
def extended(df):
    rows=[]
    for text in df.text.fillna(''):
        s=text.lower().replace('ё','е')
        clauses=re.split(r'(?<=[.!?;])\s*|\s+(?:но|однако|зато|правда|особенно)\s+',s)
        neg=re.compile(r'\b(?:не|нет|плох|ужас|отврат|разочар|минус|единствен|зря|недостат|худш)')
        lists=[[],[],[],[],[]]
        for p in patterns:
            matches=list(p.finditer(s))
            counts=[len(p.findall(c)) for c in clauses]
            values=[max(counts),sum(k>0 for k in counts),sum(k for k,c in zip(counts,clauses) if neg.search(c)),
                    (matches[0].start()+1)/(len(s)+1) if matches else -1,
                    (matches[-1].end()+1)/(len(s)+1) if matches else -1]
            for dest,v in zip(lists,values): dest.append(v)
        rows.append(np.ravel(lists))
    return np.column_stack([numbers(df),np.asarray(rows)])
def prepare(a,b):
    ta=a.text.fillna('').str.lower().str.replace('ё','е');tb=b.text.fillna('').str.lower().str.replace('ё','е')
    def tf(ta,tb,**kw):
        vec=TfidfVectorizer(min_df=2,sublinear_tf=True,dtype=np.float32,**kw)
        return vec.fit_transform(ta),vec.transform(tb)
    def prefixes(s):
        return s.map(lambda row:' '.join(t[:5] for t in re.findall(r'\w+',row)))
    mats=[tf(ta,tb,ngram_range=(1,2)),tf(ta,tb,analyzer='char_wb',ngram_range=(3,5),max_features=100000),tf(prefixes(ta),prefixes(tb),ngram_range=(1,2))]
    x,v=(hstack(z,format='csr') for z in zip(*mats))
    scaler=StandardScaler()
    f=scaler.fit_transform(numbers(a))*.16
    fv=scaler.transform(numbers(b))*.16
    rich=hstack([x,csr_matrix(f)],format='csr'); rv=hstack([v,csr_matrix(fv)],format='csr')
    return x,v,rich,rv

def margins(x,rich,y,v,rv):
    base=LinearSVC(C=.85,dual=True,random_state=48).fit(rich,y).decision_function(rv)
    learned=[]
    binary=x.sign()
    for k in range(6):
        pos=y==k
        p=np.asarray(binary[pos].sum(axis=0)).ravel()
        n=np.asarray(binary[~pos].sum(axis=0)).ravel()
        # Надёжность слова по частоте в классе и остальных текстах, со сглаживанием.
        ratio=np.log((p+2)/(p.sum()+2*len(p)))-np.log((n+2)/(n.sum()+2*len(n)))
        weight=(.3+np.abs(ratio)).astype('float32')
        mod=LinearSVC(C=1.2,dual=True,random_state=48).fit(x.multiply(weight),pos)
        learned.append(mod.decision_function(v.multiply(weight)))
    return np.column_stack([base,np.asarray(learned).T])

def models(a,b):
    x,v,r,rv=prepare(a,b)
    y=a.topic.to_numpy()
    oof=np.zeros((len(a),12))
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=48).split(a,y,group(a)):
        oof[va]=margins(x[tr],r[tr],y[tr],x[va],r[va])
    pred=margins(x,r,y,v,rv)
    ef=extended(a); ev=extended(b)
    meta=np.column_stack([oof,ef]); mv=np.column_stack([pred,ev])
    scale=StandardScaler()
    lin=LogisticRegression(C=.12,max_iter=600).fit(scale.fit_transform(meta),y).predict_proba(scale.transform(mv))
    boost=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=9,l2_regularization=12,random_state=48).fit(meta,y).predict_proba(mv)
    return [pred[:,:6].argmax(1),lin.argmax(1),(.5*lin+.5*boost).argmax(1)]

scores={'v1':[],'linear stacking':[],'blended stacking':[]}
for tr,va in StratifiedGroupKFold(4,shuffle=True,random_state=27).split(train,train.topic,group(train)):
    for name,p in zip(scores,models(train.iloc[tr],train.iloc[va])):
        scores[name].append(accuracy_score(train.topic.iloc[va],p))
    print(scores,flush=True)
name=max(scores,key=lambda k:np.mean(scores[k]))
if name!='v1' and sum(a>b for a,b in zip(scores[name],scores['v1']))>=3:
    pred=models(train,test)[list(scores).index(name)]
    finish(10,sample,test,pred,'Accuracy',scores,name,'Внешние фолды как у v1. Внутри обучающей части три фолда для признаков метамодели. TF-IDF строится только на внешней обучающей части. Взвешивание признаков по темам обучается отдельно на каждой внутренней обучающей части.',version='v2')
