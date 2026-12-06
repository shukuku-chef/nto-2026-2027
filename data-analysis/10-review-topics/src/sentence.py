"""Document classification using latent sentence embeddings and train-only topic prototypes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import re
import numpy as np
from scipy.special import softmax
from scipy.sparse import csr_matrix,hstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
from sklearn.metrics import accuracy_score,confusion_matrix
from common import inputs,finish,ROOT
from lexical import prefixes,phrases,dense,predict as fit_base

def split_sentences(text):
    text=str(text).replace('\\n','. ').lower().replace('ё','е')
    parts=[s.strip() for s in re.split(r'[.!?;\n]+|\s+(?=но\s|однако\s|зато\s)',text) if re.search(r'\w',s)]
    parts=parts or [text]
    return parts if len(parts)<=30 else parts[:14]+parts[-16:]
def tokenize(s):
    tokens=re.findall(r'[а-яa-z0-9]+',s)
    return ['w'+t[:5] for t in tokens]+['g'+t[:3] for t in tokens if len(t)>4]+['b'+a[:4]+'_'+b[:4] for a,b in zip(tokens,tokens[1:])]
def embed(df,model=None):
    docs=[split_sentences(s) for s in df.text.fillna('')]
    sentences=[s for d in docs for s in d]
    if model is None:
        vec=TfidfVectorizer(tokenizer=tokenize,token_pattern=None,lowercase=False,min_df=2,max_features=18000,sublinear_tf=True,dtype=np.float32)
        counts=vec.fit_transform(sentences)
        svd=TruncatedSVD(n_components=72,n_iter=5,random_state=112)
        values=svd.fit_transform(counts)
        model=(vec,svd)
    else:
        vec,svd=model
        values=svd.transform(vec.transform(sentences))
    # Частичное отбеливание снижает влияние общих для всех тем направлений.
    values=normalize(values/np.sqrt(svd.singular_values_.clip(min=1)))
    offsets=np.cumsum([len(s) for s in docs])[:-1]
    return np.split(values,offsets),model

def prototypes(docs,y):
    # Короткие отзывы надёжнее приближают тему отдельного предложения.
    centroids=[]
    for cls in range(6):
        relevant=[d for d,label in zip(docs,y) if label==cls]
        pool=np.vstack(relevant)
        weights=np.concatenate([np.full(len(d),1/len(d)**1.4,dtype=np.float32) for d in relevant])
        cluster=MiniBatchKMeans(n_clusters=7,random_state=110+cls,batch_size=256,n_init=3)
        cluster.fit(pool,sample_weight=weights)
        centroids.append(normalize(cluster.cluster_centers_))
    return np.vstack(centroids)
def represent(docs,proto):
    rows=[]
    for d in docs:
        scores=(d@proto.T).reshape(len(d),6,7)
        evidence=scores.max(2)
        # Разница с сильнейшей альтернативой отличает специфические предложения от общих.
        other=np.max(np.where(np.eye(6,dtype=bool)[None,:,:],-5,evidence[:,None,:]),axis=2)
        specificity=evidence-other
        topic_mean=evidence.mean(0)
        topic_mean.sort()
        parts=[d.mean(0),d[0]*.4,d[-1]*.4,
               scores.max(0).ravel(),scores.mean(0).ravel(),
               specificity.max(0),specificity.mean(0),specificity[0],specificity[-1],
               (specificity>.03).mean(0),np.array([np.log1p(len(d)),topic_mean[-1]-topic_mean[-2]])]
        rows.append(np.concatenate(parts))
    return np.array(rows)
def fit_semantic(a):
    docs,encoder=embed(a)
    y=a.topic.to_numpy()
    fold=StratifiedKFold(4,shuffle=True,random_state=929)
    x=None
    for tr,va in fold.split(a,y):
        proto=prototypes([docs[i] for i in tr],y[tr])
        feats=represent([docs[i] for i in va],proto)
        # Кластерные номера конкретного фолда произвольны; сортируем сходства внутри каждой темы.
        feats=canonical(feats)
        if x is None: x=np.empty((len(a),feats.shape[1]))
        x[va]=feats
    scaler=StandardScaler();x=scaler.fit_transform(x)
    learner=LogisticRegression(C=.025,max_iter=500).fit(x,y)
    return dict(encoder=encoder,prototypes=prototypes(docs,y),scaler=scaler,learner=learner)
def canonical(x):
    start=72*3
    for k in range(2):
        lo=start+k*42
        view=x[:,lo:lo+42].reshape(len(x),6,7)
        view.sort(axis=2)
    return x
def semantic_scores(state,df):
    docs,_=embed(df,state['encoder'])
    x=canonical(represent(docs,state['prototypes']))
    return state['learner'].decision_function(state['scaler'].transform(x))
def base_scores(model,df):
    text=df.text.fillna('').str.lower().str.replace('ё','е')
    columns=[text,text,prefixes(text),prefixes(phrases(text))]
    parts=[v.transform(t)*w for t,(v,w) in zip(columns,model['vectorizers'])]
    parts.append(csr_matrix(model['scaler'].transform(dense(df))*.085))
    x=hstack(parts,format='csr')
    return .65*np.log(model['linear'].predict_proba(x)+1.e-12)+1.05*model['svm'].decision_function(x)
def combined(base,semantic):
    b=base-base.mean(1,keepdims=True); s=semantic-semantic.mean(1,keepdims=True)
    return .78*b+.22*s
def fit_predict(a,b):
    base=fit_base(a,b,return_state=True)
    logits=base_scores(base,b)
    del base
    sem=fit_semantic(a)
    raw=semantic_scores(sem,b)
    return {'v2':logits.argmax(1),'sentence prototypes':raw.argmax(1),'sentence blend':combined(logits,raw).argmax(1)}
if __name__=='__main__':
    train,test,sample=inputs(10)
    path=Path(__file__).parent
    group=train.text.str.lower().str.replace(r'\W+','',regex=True)
    audits={}
    for name,folds in [('group',StratifiedGroupKFold(4,shuffle=True,random_state=27).split(train,train.topic,group)),
                       ('history',StratifiedKFold(5,shuffle=True,random_state=31415).split(train,train.topic))]:
        scores={}
        full={}
        for tr,va in folds:
            pred=fit_predict(train.iloc[tr],train.iloc[va])
            for typ,values in pred.items():
                scores.setdefault(typ,[]).append(accuracy_score(train.topic.iloc[va],values))
                full.setdefault(typ,np.zeros(len(train),dtype=int))[va]=values
            print(name,scores,flush=True)
        matrix={k:confusion_matrix(train.topic,v).tolist() for k,v in full.items()}
        audits[name]=dict(scores=scores,confusion=matrix)
    (path/'sentence_audit.json').write_text(json.dumps(audits,indent=2))
    # До обучения зафиксированы условия выигрыша на большинстве фолдов каждого разбиения.
    viable=True
    for audit in audits.values():
        v=audit['scores']
        gains=np.subtract(v['sentence blend'],v['v2'])
        viable &= bool((gains>0).sum()>len(gains)/2 and gains.mean()>=.002)
    if viable:
        from modelio import save_verified
        basemodel=fit_base(train,test,return_state=True)
        from sentence import predict,fit_semantic as fit_saved_semantic
        state={'base':basemodel,'semantic':fit_saved_semantic(train)}
        pred=predict(state,test)
        finish(10,sample,test,pred,'Accuracy',audits['group']['scores'],'sentence blend','Четыре исходных и пять исторических фолдов. Прототипы обучаются по предложениям из размеченных отзывов, представление и прототипы исключают внешнюю отложенную часть.',version='v3')
        save_verified(path,'v3',state,predict,test,ROOT/'outbox/C_10_v3.csv','topic',{'base':.78,'semantic':.22,'svd':72,'prototypes_per_topic':7})

def predict(state,df):
    return combined(base_scores(state['base'],df),semantic_scores(state['semantic'],df)).argmax(1)
