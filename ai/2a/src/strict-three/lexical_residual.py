"""Correct OOF log probabilities with lexical evidence from neighboring claims."""
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from relation import words

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('baseline')
parser.add_argument('--output', required=True)
args = parser.parse_args()
train, test, sample = [pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
labels = np.array(['contradicted','not_stated','supported'])
y = pd.Categorical(train.label,categories=labels).codes
frame = pd.concat([train,test],ignore_index=True)
with np.load(root/f'{args.baseline}-probs.npz') as raw:
    prior = np.log(np.vstack([raw['train'],raw['test']]).clip(1e-7))
rows = [None]*len(frame)
def tokens(text):
    return [w[:6] if w.isalpha() else w for w in words(text)]
for post, group in frame.groupby('text',sort=False):
    source = set(tokens(post))
    claims = {i:tokens(v) for i,v in group.claim.items()}
    for i, claim in claims.items():
        sibling = max((v for j,v in claims.items() if j!=i),key=lambda v:SequenceMatcher(None,claim,v,autojunk=False).ratio(),default=[])
        match = SequenceMatcher(None,claim,sibling,autojunk=False)
        features = Counter({'claim/'+w for w in claim})
        features.update({'absent/'+w for w in claim if w not in source})
        features.update({'bigram/'+a+' '+b for a,b in zip(claim,claim[1:])})
        if match.ratio() >= .45:
            for tag,a,b,c,d in match.get_opcodes():
                if tag=='equal':
                    continue
                for role, span in [('own',claim[a:b]),('other',sibling[c:d])]:
                    features.update({role+'/'+str(w in source)+'/'+w for w in span})
        rows[i] = features
n = len(train)
oof = np.empty_like(prior[:n])
tests = []
for fit, held in StratifiedGroupKFold(5,shuffle=True,random_state=730).split(train,y,train.text):
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform([rows[i] for i in fit])
    columns = matrix.getnnz(axis=0)>=4
    x = normalize(matrix[:,columns])
    def loss(flat):
        weights = flat.reshape(-1,3)
        score = prior[fit]+x@weights
        prob = softmax(score,axis=1)
        loss_value = (logsumexp(score,axis=1)-score[np.arange(len(fit)),y[fit]]).sum()
        prob[np.arange(len(fit)),y[fit]] -= 1
        return loss_value+.5*np.sum(weights**2), (x.T@prob+weights).ravel()
    fit_result = minimize(loss,np.zeros(x.shape[1]*3),jac=True,method='L-BFGS-B')
    weights = fit_result.x.reshape(-1,3)
    indices = np.r_[held,np.arange(n,len(frame))]
    q = normalize(vectorizer.transform([rows[i] for i in indices])[:,columns])
    prob = softmax(prior[indices]+q@weights,axis=1)
    oof[held] = prob[:len(held)]
    tests.append(prob[len(held):])
test_prob = np.mean(tests,axis=0)
np.savez(root/f'{args.output}-probs.npz',train=oof,test=test_prob)
test[['id']].assign(label=labels[test_prob.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)
print(100*f1_score(y,oof.argmax(1),average='macro'))
