"""Small supervised review model, initialized with within-train window co-occurrences."""
import re
from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
import torch
from torch import nn
from torch.nn import functional as F
from lexical import groups,dense
from sklearn.preprocessing import StandardScaler

LENGTH=144
def words(text):
    tokens=re.findall(r'[а-яa-z]+|\d+|[.!?,;:]',str(text).lower().replace('ё','е').replace('\\n',' . '))
    return tokens if len(tokens)<=LENGTH else tokens[:72]+tokens[-72:]
def keys(token):
    return ('w'+token,'p'+token[:4],'s'+token[:6],'e'+token[-4:])
def lexical(token):
    return [int(bool(pattern.match(token))) for group in groups for pattern in group]
def prepare_basis(docs):
    counts=Counter(t[:5] for doc in docs for t in doc)
    vocab={t:i+2 for i,(t,n) in enumerate((v for v in sorted(counts.items()) if v[1]>=2))}
    ids=[np.array([vocab.get(t[:5],1) for t in d],dtype=int) for d in docs]
    size=len(vocab)+2
    i=[];j=[];data=[]
    for gap in [1,2,3]:
        left=np.concatenate([doc[:-gap] for doc in ids]);right=np.concatenate([doc[gap:] for doc in ids])
        i.extend([left,right]);j.extend([right,left]);data.extend([np.full(len(left),1/gap,dtype=np.float32)]*2)
    raw=coo_matrix((np.concatenate(data),(np.concatenate(i),np.concatenate(j))),shape=(size,size)).tocsr()
    raw.sum_duplicates()
    freq=np.asarray(raw.sum(1)).ravel().clip(1)
    co=raw.tocoo()
    cprior=freq**.75
    ppmi=np.maximum(np.log((co.data*cprior.sum())/(freq[co.row]*cprior[co.col])),0)
    matrix=coo_matrix((ppmi,(co.row,co.col)),shape=raw.shape).tocsr()
    svd=TruncatedSVD(n_components=36,n_iter=4,random_state=752)
    table=normalize(svd.fit_transform(matrix)/np.sqrt(svd.singular_values_))*4
    # Back off to the average of similarly spelled in-vocabulary stems.
    backoff={}
    for stem,idx in vocab.items():
        key=stem[:3]
        if key not in backoff: backoff[key]=[np.zeros(36,dtype=np.float32),0]
        weight=np.sqrt(counts[stem]);backoff[key][0]+=weight*table[idx];backoff[key][1]+=weight
    backoff={k:vec/n for k,(vec,n) in backoff.items()}
    keys_freq=Counter(k for doc in docs for t in set(doc) for k in keys(t))
    key_id={k:i+1 for i,(k,n) in enumerate((v for v in sorted(keys_freq.items()) if v[1]>=2))}
    return {'vocab':vocab,'context':table,'backoff':backoff,'key_id':key_id}
def encode(basis,docs):
    unique=sorted(set(t for doc in docs for t in doc));vid={t:i+1 for i,t in enumerate(unique)}
    static=np.zeros((len(unique)+1,49),np.float32); subs=np.zeros((len(unique)+1,4),int)
    stems=np.zeros(len(unique)+1,int)
    for t,i in vid.items():
        stem=t[:5];key=basis['vocab'].get(stem,1); stems[i]=key
        vec=basis['context'][key] if key!=1 else basis['backoff'].get(t[:3],basis['context'][1])
        static[i]=np.r_[vec,lexical(t),min(1,len(t)/12)]
        subs[i]=[basis['key_id'].get(k,0) for k in keys(t)]
    x=np.zeros((len(docs),LENGTH),int)
    for i,doc in enumerate(docs):
        x[i,:len(doc)]=[vid[t] for t in doc]
    return x,static,subs,stems
def nb_table(x,subs,y,key_count):
    counts=np.zeros((key_count+1,6))
    for row,label in zip(x,y):
        ids=np.unique(subs[np.unique(row)].ravel());counts[ids[ids>0],label]+=1
    class_size=np.bincount(y,minlength=6);prior=class_size/class_size.sum()
    # Shrink infrequent word-class associations towards the class prevalence.
    ratio=np.log((counts+10*prior)/(counts.sum(1,keepdims=True)+10)/prior)
    return np.clip(ratio,-2.5,2.5).astype('float32')
def token_nb(table,subs):
    # Four log-ratios represent exact spelling and independent smoothing levels.
    return table[subs].reshape(len(subs),24)
class ReviewNet(nn.Module):
    def __init__(self,n_stems,n_dense):
        super().__init__()
        self.stem=nn.Embedding(n_stems,12,padding_idx=0)
        nn.init.normal_(self.stem.weight,std=.10)
        self.token=nn.Linear(49+24+12,44)
        self.context=nn.Conv1d(44,40,3,padding=1)
        self.attention=nn.Linear(40,6)
        self.value=nn.Linear(40,6)
        self.doc=nn.Sequential(nn.Linear(40*2+n_dense,70),nn.LayerNorm(70),nn.GELU(),nn.Dropout(.35),nn.Linear(70,6))
        self.drop=nn.Dropout(.22)
    def forward(self,static,nb,stems,mask,dense):
        h=torch.cat([self.drop(static),self.drop(nb),self.stem(stems)],-1)
        h=F.gelu(self.token(h)); h=h*mask[:,:,None]
        h=F.gelu(self.context(h.transpose(1,2)).transpose(1,2))
        value=self.value(h); att=self.attention(h).masked_fill(~mask[:,:,None],-1000).softmax(1)
        weighted=(att*value).sum(1)
        mean=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True).clamp(min=1)
        maximum=h.masked_fill(~mask[:,:,None],-20).amax(1)
        return self.doc(torch.cat([mean,maximum,dense],1))+weighted
def fit(df):
    docs=[words(s) or ['.'] for s in df.text.fillna('')]
    basis=prepare_basis(docs);x,static,subs,stems=encode(basis,docs)
    y=df.topic.to_numpy(); nkeys=len(basis['key_id'])
    table=nb_table(x,subs,y,nkeys)
    # Each document's supervised token evidence is computed without that document's label.
    foldids=np.zeros(len(df),int); inner=[]
    for k,(tr,va) in enumerate(StratifiedKFold(4,shuffle=True,random_state=747).split(x,y)):
        foldids[va]=k;inner.append(token_nb(nb_table(x[tr],subs,y[tr],nkeys),subs))
    scal=StandardScaler()
    f=np.clip(scal.fit_transform(dense(df)),-5,5).astype(np.float32)
    tensor=torch.from_numpy
    torch.manual_seed(772)
    net=ReviewNet(len(basis['vocab'])+2,f.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0022,weight_decay=.012)
    rng=np.random.default_rng(772);snap=[]
    for epoch in range(13):
        net.train()
        if epoch==8:
            for g in opt.param_groups:g['lr']=.0010
        for batch in np.array_split(rng.permutation(len(y)),(len(y)+47)//48):
            bx=x[batch]
            length=max(1,int((bx!=0).sum(1).max()));bx=bx[:,:length]
            bnb=np.zeros((*bx.shape,24),dtype=np.float32)
            for k,tab in enumerate(inner):
                which=foldids[batch]==k;bnb[which]=tab[bx[which]]
            logits=net(tensor(static[bx]),tensor(bnb),tensor(stems[bx]),tensor(bx!=0),tensor(f[batch]))
            loss=F.cross_entropy(logits,tensor(y[batch]),label_smoothing=.04)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        if epoch in [7,10,12]:
            snap.append({k:v.detach().clone() for k,v in net.state_dict().items()})
    averaged={k:torch.stack([s[k] for s in snap]).mean(0).numpy() for k in snap[0]}
    return dict(basis=basis,table=table,scaler=scal,weights=averaged)
def predict(state,df):
    docs=[words(s) or ['.'] for s in df.text.fillna('')]
    x,static,subs,stems=encode(state['basis'],docs)
    table=token_nb(state['table'],subs)
    f=np.clip(state['scaler'].transform(dense(df)),-5,5).astype(np.float32)
    net=ReviewNet(len(state['basis']['vocab'])+2,f.shape[1]);net.load_state_dict({k:torch.from_numpy(v) for k,v in state['weights'].items()})
    net.eval();outputs=[]
    with torch.no_grad():
        for start in range(0,len(df),48):
            bx=x[start:start+48];length=max(1,int((bx!=0).sum(1).max()));bx=bx[:,:length]
            raw=net(*(torch.from_numpy(t) for t in [static[bx],table[bx],stems[bx],bx!=0,f[start:start+48]]))
            outputs.append(raw.numpy())
    return np.vstack(outputs)
