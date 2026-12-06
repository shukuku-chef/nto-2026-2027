"""Correct a calibrated verifier using outcomes on similar, independently held-out training posts."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('baseline')
parser.add_argument('--output',required=True)
parser.add_argument('--states',default='modern-states.npy')
args=parser.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{part}.csv') for part in ('train','test','sample_submission')]
frame=pd.concat((tr,te),ignore_index=True)
n=len(tr)
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=classes).codes
with np.load(root/f'{args.baseline}-probs.npz') as scores:
    prior=np.vstack([scores['train'],scores['test']]).clip(1e-7)
edit=['']*len(frame)
for post,g in frame.groupby('text',sort=False):
    words={i:claim.lower().split() for i,claim in g.claim.items()}
    for i,tokens in words.items():
        nearest=max((words[j] for j in words if j!=i),key=lambda other:SequenceMatcher(None,tokens,other,autojunk=False).ratio(),default=[])
        alignment=SequenceMatcher(None,tokens,nearest,autojunk=False)
        if alignment.ratio() < .45:
            edit[i]=' '.join(tokens)
            continue
        detail=[]
        for tag,a,b,c,d in alignment.get_opcodes():
            if tag=='equal':continue
            detail.extend('a'+token for token in tokens[a:b])
            detail.extend('b'+token for token in nearest[c:d])
            detail.extend('g'+token for token in tokens[max(0,a-2):a]+tokens[b:b+2])
        edit[i]=' '.join(detail) or 'equal'
edit=np.array(edit,dtype=object)
hidden=np.load(root/args.states,mmap_mode='r')
rng=np.random.default_rng(42)
projection=rng.normal(size=(hidden.shape[1],128)).astype('f')/np.sqrt(hidden.shape[1])
states=np.vstack([hidden[start:start+256].astype('f')@projection for start in range(0,len(hidden),256)])
group=pd.factorize(frame.text)[0]
targets=np.eye(3)[y]
def predict(fit,queries):
    vec=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,dtype=np.float32)
    examples=vec.fit_transform(edit[fit])
    transform=normalize(states-states[fit].mean(0))
    parts=[]
    for start in range(0,len(queries),64):
        ix=queries[start:start+64]
        lexical=(vec.transform(edit[ix])@examples.T).toarray()
        similarity=.60*(transform[ix]@transform[fit].T)+.40*lexical
        ids=np.argpartition(similarity,-48,axis=1)[:,-48:]
        scores=np.take_along_axis(similarity,ids,axis=1)
        neighbors=fit[ids]
        weights=softmax(9*scores,axis=1)
        # Several sibling claims from one post contribute less independent evidence.
        for row,ns in enumerate(neighbors):
            _,inverse,counts=np.unique(group[ns],return_inverse=True,return_counts=True)
            weights[row]/=counts[inverse]
        weights/=weights.sum(1,keepdims=True)
        actual=np.einsum('bk,bkc->bc',weights,targets[neighbors])
        expected=np.einsum('bk,bkc->bc',weights,prior[neighbors])
        adjustment=np.log((actual+.12)/(expected+.12))
        parts.append(softmax(np.log(prior[ix])+adjustment,axis=1))
    return np.vstack(parts)
oof=np.empty((n,3));test_parts=[]
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=436).split(tr,y,tr.text):
    oof[held]=predict(fit,held)
    test_parts.append(predict(fit,np.arange(n,len(frame))))
prediction=np.mean(test_parts,axis=0)
print('Grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'))
np.savez(root/f'{args.output}-probs.npz',train=oof,test=prediction)
te[['id']].assign(label=classes[prediction.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)
