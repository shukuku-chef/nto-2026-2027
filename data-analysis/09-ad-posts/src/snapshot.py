from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modelio import save_verified
from common import ROOT,inputs
from v2 import models,markers,rank,clean,features
from scipy.sparse import csr_matrix,hstack

def predict(model,df):
    text=df.text.fillna('').map(clean)
    x=hstack([v.transform(text) for v in model['vectorizers']],format='csr')
    ids=model['encoder'].transform(df[['channel','channel_category']])
    nums=csr_matrix(model['scaler'].transform(features(df))*.27)
    full,pure,nb=model['linear']
    score=rank(full.decision_function(hstack([x,ids*.22,nums])))
    textscore=rank(pure.decision_function(x))
    supervised=rank(nb.decision_function(x.multiply(model['relevance'])))
    marker=rank(model['tree'].predict_proba(markers(df))[:,1])
    return .40*score+.22*textscore+.23*supervised+.15*marker
if __name__=='__main__':
    train,test,_=inputs(9)
    state=models(train,test,return_state=True)
    save_verified(Path(__file__).parent,'v2',state,predict,test,ROOT/'outbox/C_9_v2.csv','is_ad',{'ensemble_weights':[.4,.22,.23,.15],'word_range':[1,2],'char_range':[3,5],'logistic_C':[5,5,3]})
