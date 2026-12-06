from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import StratifiedKFold,LeaveOneGroupOut
from sklearn.linear_model import Ridge
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'3'))
from solve import train,estimate
def features(d,ctr):
    x=d[['x','y','z']].to_numpy()-ctr
    r=np.linalg.norm(x,axis=1)
    u=x/r[:,None];a,b,c=u.T
    return r,np.c_[a*a-1/3,b*b-1/3,c*c-1/3,a*b,b*c,a*c]*r[:,None]/20
def predict(tr,va,name):
    state={};ref=estimate(tr,va,'Радиальное расстояние',state)
    if name=='A_3_v1':return ref
    r,x=features(tr,state['center']);v,z=features(va,state['center'])
    g=tr.charge.to_numpy();means=np.bincount(g,r)/np.bincount(g)
    reg=Ridge(alpha=15,fit_intercept=False).fit(x,r-means[g])
    return state['classifier'].predict((v-reg.predict(z))[:,None])
if __name__=='__main__':
    out=[]
    for group,folds in [('main',StratifiedKFold(5,shuffle=True,random_state=71).split(train,train.charge)),('seed2',StratifiedKFold(5,shuffle=True,random_state=712).split(train,train.charge)),('color',LeaveOneGroupOut().split(train,train.charge,train.color))]:
        for j,(a,b) in enumerate(folds):
            for name in ['A_3_v1','ellipsoid']:
                p=predict(train.iloc[a],train.iloc[b],name)
                out.append(dict(group=group,fold=j,name=name,n=len(b),correct=sum(p==train.iloc[b].charge)))
    d=pd.DataFrame(out);d.to_csv(folder/'points_folds.csv',index=False);print(d.groupby(['group','name']).correct.sum())
