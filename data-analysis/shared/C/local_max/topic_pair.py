"""One-versus-one weighted SVMs compare specific alternative topics in discourse windows."""
from pathlib import Path
import sys,os,re,json,time
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent));sys.path.insert(0,str(D.parent/'10'))
import numpy as np
from scipy.sparse import hstack,csr_matrix
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
from common import inputs
from lexical import dense,prefixes
import joblib

def windows(df):
    full=df.text.fillna('').str.lower().str.replace('ё','е').str.replace('\\n','. ',regex=False)
    def focus(text):
        chunks=re.split(r'\b(?:но|однако|кроме|единственн\w*|особенно|главн\w*|зато|больше всего|в итоге|к сожалению)\b',text)
        if len(chunks)>1:return ' '.join(chunks[1:])
        parts=[s for s in re.split(r'[.!?;]+',text) if len(s.strip())>2]
        return ' '.join([parts[0],parts[-1]]) if len(parts)>1 else text
    return full,full.map(focus)
def matrices(df,state=None):
    full,focus=windows(df)
    if state is None:
        w=TfidfVectorizer(min_df=2,ngram_range=(1,2),dtype=np.float32,sublinear_tf=True);w.fit(prefixes(full))
        c=TfidfVectorizer(analyzer='char_wb',min_df=3,ngram_range=(3,5),max_features=100000,dtype=np.float32,sublinear_tf=True);c.fit(full)
        sc=StandardScaler().fit(dense(df));state=(w,c,sc)
    w,c,sc=state
    x=hstack([w.transform(prefixes(full)),c.transform(full)],format='csr')
    f=hstack([w.transform(prefixes(focus)),c.transform(focus)],format='csr')
    nums=csr_matrix(np.clip(sc.transform(dense(df)),-5,5)*.11,dtype=np.float32)
    return x,f,nums,state
def fit(df):
    x,f,nums,state=matrices(df)
    y=df.topic.to_numpy()
    binary=x.sign();counts=np.stack([np.asarray(binary[y==i].sum(0)).ravel() for i in range(6)])
    size=np.bincount(y);trained=[]
    for i in range(6):
        for j in range(i+1,6):
            # Paired shrinkage towards pooled term frequency, with 4 pseudo documents per class.
            prior=((counts[i]+counts[j]+1)/(size[i]+size[j]+2))
            a=(counts[i]+1+4*prior)/(size[i]+6)
            b=(counts[j]+1+4*prior)/(size[j]+6)
            reliable=np.sqrt((counts[i]+counts[j])/(counts[i]+counts[j]+8))
            weight=(.55+np.abs(np.log(a/b))*reliable).astype(np.float32)
            ix=np.flatnonzero((y==i)|(y==j))
            design=hstack([x[ix].multiply(weight),f[ix].multiply(.48*weight),nums[ix]],format='csr')
            lr=LinearSVC(C=.7,dual=True,random_state=73,max_iter=1500).fit(design,y[ix]==i)
            trained.append((i,j,weight,lr))
    return dict(pipeline=state,pairs=trained)
def predict(model,df):
    x,f,nums,_=matrices(df,model['pipeline']);odds=np.zeros((len(df),6,6))
    for i,j,w,mod in model['pairs']:
        design=hstack([x.multiply(w),f.multiply(.48*w),nums],format='csr')
        margin=mod.decision_function(design)
        odds[:,i,j]=margin;odds[:,j,i]=-margin
    # Pairwise coupling by repeated Bradley-Terry updates. Each pair supplies a smoothed win fraction.
    obs=expit(2.6*odds); wins=obs.sum(axis=2)-.5
    strength=np.full((len(df),6),1/6)
    for _ in range(16):
        inverse=1/(strength[:,:,None]+strength[:,None,:])
        denom=inverse.sum(axis=2)-np.diagonal(inverse,axis1=1,axis2=2)
        strength=wins/denom;strength/=strength.sum(1,keepdims=True)
    return np.log(strength.clip(1e-8))
def main():
    a,b,_=inputs(10)
    norm=a.text.fillna('').str.lower().str.replace(r'\W+','',regex=True);ids=np.argsort(a.id.to_numpy())
    folds={'group':list(StratifiedGroupKFold(4,shuffle=True,random_state=27).split(a,a.topic,norm)),
           'history':list(StratifiedKFold(5,shuffle=True,random_state=31415).split(a,a.topic)),
           'id_holdout':[(ids[:3200],ids[3200:])]}
    for mode,splits in folds.items():
        for i,(tr,va) in enumerate(splits):
            output=D/f'pair_{mode}_{i}.npz'
            if output.exists():continue
            state=fit(a.iloc[tr]);raw=predict(state,a.iloc[va])
            np.savez_compressed(output,pair=raw,id=a.iloc[va].id,y=a.iloc[va].topic)
            print(mode,i,np.mean(raw.argmax(1)==a.iloc[va].topic),flush=True)
if __name__=='__main__':main()
