"""Combine lexical and topical similarity in a nonlinear SVM."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs,finish
from lexical import dense
import numpy as np
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
import re

def make(a,b):
    ta=a.text.fillna('').str.lower().str.replace('ё','е')
    tb=b.text.fillna('').str.lower().str.replace('ё','е')
    def projections(aa,bb,w,**kw):
        vec=TfidfVectorizer(min_df=2,sublinear_tf=True,dtype=np.float32,**kw)
        x=vec.fit_transform(aa); v=vec.transform(bb)
        return (x@x.T).toarray()*w,(v@x.T).toarray()*w
    def prefixes(s):
        return s.map(lambda row:' '.join(t[:5] for t in re.findall(r'\w+',row)))
    kt,kv=projections(ta,tb,.25,ngram_range=(1,2))
    for u,v in [projections(ta,tb,.45,analyzer='char_wb',ngram_range=(3,5),max_features=100000),
                projections(prefixes(ta),prefixes(tb),.3,ngram_range=(1,2))]:
        kt+=u;kv+=v
    sc=StandardScaler()
    f=np.clip(sc.fit_transform(dense(a)),-5,5);fv=np.clip(sc.transform(dense(b)),-5,5)
    t1=rbf_kernel(f,gamma=.008); v1=rbf_kernel(fv,f,gamma=.008)
    t2=rbf_kernel(f,gamma=.035);v2=rbf_kernel(fv,f,gamma=.035)
    # Квадратичная часть позволяет одинаковым сочетаниям слов получать больший вес.
    def blend(words,topicwide,topicnarrow):
        return words+.3*words**2+.42*topicwide+.38*topicnarrow+.7*words*topicwide
    kt=blend(kt,t1,t2);kv=blend(kv,v1,v2)
    freq=a.topic.value_counts(normalize=True)
    votes=[]
    for c,w in [(2,0.),(4,.25)]:
        model=SVC(C=c,kernel='precomputed',class_weight={i:float((1/(6*freq[i]))**w) for i in range(6)},decision_function_shape='ovo')
        model.fit(kt,a.topic)
        scores=model.decision_function(kv)
        # Сглаженное попарное голосование. Положительный отступ означает первый класс.
        totals=np.zeros((len(b),6)); q=0
        for i in range(6):
            for j in range(i+1,6):
                s=np.tanh(scores[:,q])
                totals[:,i]+=s; totals[:,j]-=s; q+=1
        votes.append(totals)
    return [(votes[0]).argmax(1),(.5*votes[0]+.5*votes[1]).argmax(1)]
if __name__=='__main__':
    train,test,sample=inputs(10)
    plans=[('group',StratifiedGroupKFold(4,shuffle=True,random_state=27).split(train,train.topic,train.text.str.lower().str.replace(r'\W+','',regex=True))),
           ('history',StratifiedKFold(5,shuffle=True,random_state=31415).split(train,train.topic))]
    audits={}
    for key,folds in plans:
        scores={'kernel':[],'kernel blend':[]}
        for tr,va in folds:
            for name,pred in zip(scores,make(train.iloc[tr],train.iloc[va])):
                scores[name].append(accuracy_score(train.topic.iloc[va],pred))
            print(key,scores,flush=True)
        audits[key]=scores
    p=Path(__file__).resolve().parent
    (p/'kernel_audit.json').write_text(json.dumps(audits,indent=2))
    lexical=json.loads((p/'lexical_audit.json').read_text())
    base=lexical['group']['expanded blend']
    winner=max(audits['group'],key=lambda k:np.mean(audits['group'][k]))
    values=audits['group'][winner]
    if sum(a>b for a,b in zip(values,base))>=3 and np.mean(values)>np.mean(base) and np.mean(audits['history'][winner])>np.mean(lexical['history']['expanded blend']):
        pred=make(train,test)[list(audits['group']).index(winner)]
        finish(10,sample,test,pred,'Accuracy',{'expanded blend':base,**audits['group']},winner,'Проверено на фолдах v1 и на пяти фолдах исторического лексического решения. Сравнение в kernel_audit.json.',version='v3')
