"""Discriminative multiple-instance model linking adjacent review sentences."""
from graph import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
def segments(frame):
    text=normalize_text(frame)
    sentences=[];ids=[];priors=[]
    for i,doc in enumerate(text):
        chunks=[c.strip() for c in re.split(r'[.!?;\n]+|\\n|\s+(?=но\s|зато\s|однако\s)',doc) if c.strip()]
        chunks=chunks[:22] or ['']
        for j,c in enumerate(chunks):
            sentences.append(c);ids.append(i)
            # Contrast cues designate a potential turn in the review, but the topic still depends on text.
            priors.append(1+.25*(j==0)+.2*(j==len(chunks)-1)+.4*bool(re.match(r'(но|однако|зато)\b',c)))
    return sentences,np.asarray(ids),np.asarray(priors)
def matrix(frame,state=None):
    spans,doc,prior=segments(frame)
    txt=pd.Series(spans)
    if state is None:
        w=TfidfVectorizer(min_df=2,max_features=14500,ngram_range=(1,2),dtype=np.float64,sublinear_tf=True)
        c=TfidfVectorizer(min_df=4,max_features=13500,analyzer='char_wb',ngram_range=(3,4),dtype=np.float64,sublinear_tf=True)
        w.fit(stems(txt));c.fit(txt);state=(w,c)
    w,c=state
    xx=sparse.hstack([w.transform(stems(txt)),c.transform(txt)],format='csr')
    # Adjacent clauses share a part of their evidence only within one review.
    link=np.flatnonzero(doc[1:]==doc[:-1])
    links=sparse.csr_matrix((np.full(len(link),.20),(link,link+1)),shape=(len(doc),len(doc)))
    ctx=xx+links@xx+links.T@xx
    return state,ctx,doc,prior
def logits(s,doc,prior):
    starts=np.r_[0,np.flatnonzero(doc[1:]!=doc[:-1])+1]
    normalizer=np.add.reduceat(prior,starts)
    # A salient group of neighboring spans can drive a topic even in a long multi-topic review.
    temperature=1.6
    mx=np.maximum.reduceat(s,starts,axis=0)
    weights=prior[:,None]*np.exp(temperature*(s-mx[doc]))
    den=np.add.reduceat(weights,starts,axis=0)
    evidence=mx+np.log(den/normalizer[:,None])/temperature
    avg=np.add.reduceat(s*prior[:,None],starts,axis=0)/normalizer[:,None]
    return .55*evidence+.45*avg,.55*weights/den[doc]+.45*prior[:,None]/normalizer[doc,None]
def fit(a):
    state,x,doc,prior=matrix(a)
    target=a.topic.to_numpy();num=x.shape[1];one=np.eye(6)[target]
    # One global classification loss prevents assigning every span the document label.
    def obj(par):
        w=par[:num*6].reshape(num,6);b=par[num*6:]
        s=x@w
        z,der=logits(s,doc,prior);z+=b
        pred=softmax(z,axis=1)
        loss=np.sum(logsumexp(z,axis=1)-z[np.arange(len(z)),target])+.35*np.square(w).sum()
        delta=pred-one
        dw=x.T@(delta[doc]*der)+.7*w
        return loss,np.r_[dw.ravel(),delta.sum(0)]
    opt=minimize(obj,np.r_[np.zeros(num*6),np.log(one.mean(0))],jac=True,method='L-BFGS-B',options={'maxiter':70,'maxcor':5,'ftol':1e-7})
    return dict(vec=state,w=opt.x[:num*6].reshape(num,6),b=opt.x[num*6:])
def predict(model,b):
    _,x,doc,prior=matrix(b,model['vec'])
    return logits(x@model['w'],doc,prior)[0]+model['b']
if __name__=='__main__':compare(pd.read_csv(root/'data/10/train.csv'),fit,predict,'discourse')
