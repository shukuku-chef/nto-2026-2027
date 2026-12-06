from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modelio import save_verified
from common import ROOT,inputs
from lexical import predict as fit,prefixes,phrases,dense
from scipy.sparse import csr_matrix,hstack
import numpy as np

def predict(model,df):
    text=df.text.fillna('').str.lower().str.replace('ё','е')
    columns=[text,text,prefixes(text),prefixes(phrases(text))]
    blocks=[v.transform(t)*w for t,(v,w) in zip(columns,model['vectorizers'])]
    blocks.append(csr_matrix(model['scaler'].transform(dense(df))*.085))
    x=hstack(blocks,format='csr')
    proba=model['linear'].predict_proba(x)
    margin=model['svm'].decision_function(x)
    return (.65*np.log(proba+1.e-12)+.35*margin*3).argmax(axis=1)
if __name__=='__main__':
    train,test,_=inputs(10)
    state=fit(train,test,return_state=True)
    save_verified(Path(__file__).parent,'v2',state,predict,test,ROOT/'outbox/C_10_v2.csv','topic',{'logistic_C':3,'svc_C':.45,'logistic_weight':.65,'margin_weight':1.05})
