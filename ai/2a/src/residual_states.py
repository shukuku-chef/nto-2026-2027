"""Learn only the corrections to a calibrated NLI posterior from contextual representations."""
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parent
tr,te,sample=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test','sample_submission')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr)
categories=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=categories).codes
base=np.load(root/'compact-modern-dual-probs.npz')
prior=np.log(np.vstack([base['train'],base['test']]).clip(1e-6)).astype('f')
hidden=np.load(root/'modern-states.npy',mmap_mode='r');width=hidden.shape[1]//4
rng=np.random.default_rng(42)
projections=[]
for j in range(4):
    arr=hidden[:,j*width:(j+1)*width].astype('f')
    # Data-independent compression, with centering and scaling fitted separately in each fold.
    mat=rng.normal(0,1/np.sqrt(256),(width,256)).astype('f')
    projections.append(arr@mat)
states=np.column_stack(projections);del projections,arr,mat
neighbor=np.arange(len(df));similarity=np.zeros(len(df),dtype='f')
for _,group in df.groupby('text',sort=False):
    tokens={i:s.lower().split() for i,s in group.claim.items()}
    for i in tokens:
        similarity[i],neighbor[i]=max(((SequenceMatcher(None,tokens[i],tokens[j],autojunk=False).ratio(),j) for j in tokens if j!=i),default=(0.,i))
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=413).split(tr,y,tr.text))
raw=np.zeros_like(prior[:n]);test=[]
for fold,(fit,held) in enumerate(folds):
    x=normalize((states-states[fit].mean(0))/states[fit].std(0).clip(.03))
    near=np.clip((similarity-.4)/.6,0,1)
    x=np.column_stack([x,(x-x[neighbor])*near[:,None],.3*(1-near),.3*near]).astype('f')
    design=x[fit];offset=prior[fit];labels=y[fit];rows=np.arange(len(fit))
    def objective(flat):
        w=flat.astype('f').reshape(-1,3)
        logit=offset+design@w
        p=softmax(logit,axis=1)
        loss=np.mean(logsumexp(logit,axis=1)-logit[rows,labels])
        p[rows,labels]-=1
        strength=.00012
        grad=(design.T@p)/len(fit)+strength*w
        return float(loss+.5*strength*(w*w).sum()),grad.ravel().astype('d')
    result=minimize(objective,np.zeros(x.shape[1]*3),jac=True,method='L-BFGS-B',options={'maxiter':60,'gtol':1e-7,'ftol':2e-9})
    w=result.x.reshape(-1,3).astype('f')
    raw[held]=x[held]@w;test.append(x[n:]@w)
grid=[0,.25,.5,.75,1.,1.5]
out=np.zeros_like(prior[:n]);chosen=[]
for fit,held in folds:
    strength=max(grid,key=lambda a:f1_score(y[fit],(prior[fit]+a*raw[fit]).argmax(1),average='macro'))
    out[held]=softmax(prior[held]+strength*raw[held],axis=1);chosen.append(strength)
pred=softmax(prior[n:]+np.mean(chosen)*np.mean(test,0),axis=1)
name='dual-state-residual'
print(name,100*f1_score(y,out.argmax(1),average='macro'),'weights',chosen,flush=True)
np.savez(root/(name+'-probs.npz'),train=out,test=pred)
te[['id']].assign(label=categories[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/(name+'.csv'),index=False)
