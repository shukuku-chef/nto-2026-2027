"""Cross-fitted topic phrase lexicons and decision model for competing evidence across clauses."""
from graph import *
from discourse import segments
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def analyze(s):
    tok=[w[:5] for w in re.findall(r'[а-яa-z0-9]+',s.lower().replace('ё','е'))]
    return tok+['+'.join(tok[i:i+2]) for i in range(len(tok)-1)]+[tok[i]+'~'+tok[i+2] for i in range(len(tok)-2)]
def counts(a):
    s=a.text.fillna('')
    vec=CountVectorizer(analyzer=analyze,min_df=3,binary=True,dtype=np.float32)
    x=vec.fit_transform(s);y=a.topic.to_numpy()
    freq=np.array([np.asarray(x[y==k].sum(0)).ravel() for k in range(6)])
    size=np.bincount(y)[:,None]
    total=freq.sum(0);other=total-freq
    # Discount rare expressions and explicitly score specificity against the strongest alternative topic.
    alpha=.6+7*(total+1)/(len(a)+2)
    beta=7.6-alpha
    lnp=np.log((freq+alpha)/(size+7.6))
    own=lnp.T
    gap=np.empty_like(own)
    for k in range(6):gap[:,k]=own[:,k]-np.delete(own,k,axis=1).max(1)
    odds=np.log((freq+alpha)/(size-freq+beta))-np.log((other+alpha)/(len(a)-size-other+beta))
    weights=(.7*odds.T+.3*gap)*np.sqrt(total[:,None]/(total[:,None]+8))
    return vec,weights.astype(np.float32)
def representation(a,state):
    vec,w=state
    spans,doc,prior=segments(a)
    x=vec.transform(spans)
    # A few distinctive expressions and both neighbors of a clause provide independent evidence.
    local=x@w
    length=np.asarray(x.sum(1)).ravel()
    local=local/np.sqrt(2+length[:,None])
    strong=np.zeros_like(local)
    for i in range(x.shape[0]):
        ids=x.indices[x.indptr[i]:x.indptr[i+1]]
        if len(ids):
            top=np.sort(w[ids],axis=0)[-3:]
            strong[i]=top.mean(0)
    local=local+.55*strong
    starts=np.r_[0,np.flatnonzero(doc[1:]!=doc[:-1])+1]
    out=[]
    for i,(l,r) in enumerate(zip(starts,np.r_[starts[1:],len(doc)])):
        v=local[l:r];t=prior[l:r]
        first=v[0];last=v[-1]
        contrast=np.average(v,axis=0,weights=t)
        adjacent=(v[:-1]+v[1:])/2 if len(v)>1 else v
        peak=v.max(0); counts=(v.argmax(1)[:,None]==np.arange(6)).mean(0)
        out.append(np.r_[first,last,contrast,peak,v.min(0),adjacent.max(0),counts,
                         np.sort(contrast)[-1]-np.sort(contrast)[-2],np.log1p(r-l),a.rating.iloc[i]])
    return np.array(out)
def fit(a):
    y=a.topic.to_numpy()
    groups=a.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
    for fold,(tr,va) in enumerate(StratifiedGroupKFold(4,shuffle=True,random_state=881).split(a,y,groups)):
        x=representation(a.iloc[va],counts(a.iloc[tr]))
        if fold==0:m=np.empty((len(a),x.shape[1]))
        m[va]=x
    scaler=StandardScaler().fit(m)
    lr=LogisticRegression(C=.25,max_iter=400).fit(scaler.transform(m),y)
    return dict(lex=counts(a),scaler=scaler,lr=lr)
def predict(s,b):
    return s['lr'].decision_function(s['scaler'].transform(representation(b,s['lex'])))
if __name__=='__main__':compare(pd.read_csv(root/'data/10/train.csv'),fit,predict,'phrase')
