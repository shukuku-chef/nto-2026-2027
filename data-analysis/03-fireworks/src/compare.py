from solve import train,test,estimate
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import least_squares
from scipy.special import softmax
import numpy as np
import pandas as pd

def alternate(tr,va,mode):
    cols=['x','y','z']
    x=tr[cols].to_numpy(); v=va[cols].to_numpy(); y=tr.charge.to_numpy()
    p=least_squares(lambda q:np.linalg.norm(x-q[:3],axis=1)-q[3:][y],np.r_[x.mean(0),[10,15,20]]).x
    if mode=='mixture':
        all_points=np.vstack([x,v,test[cols].to_numpy()])
        for _ in range(5):
            dist=np.linalg.norm(all_points-p[:3],axis=1)
            weights=softmax(-.5*(dist[:,None]-p[None,3:])**2,axis=1)
            weights[:len(x)]=np.eye(3)[y]
            p=least_squares(lambda q:((np.linalg.norm(all_points-q[:3],axis=1)[:,None]-q[None,3:])*np.sqrt(weights)).ravel(),p).x
    return np.argmin(abs(np.linalg.norm(v-p[:3],axis=1)[:,None]-p[None,3:]),axis=1)
if __name__=='__main__':
    for mode in ('v1','least squares','mixture'):
        results=[]
        for a,b in StratifiedKFold(5,shuffle=True,random_state=71).split(train,train.charge):
            tr,va=train.iloc[a],train.iloc[b]
            pred=estimate(tr,va,'Радиальное расстояние') if mode=='v1' else alternate(tr,va,mode)
            results.append(float(np.mean(pred==va.charge)))
        print(mode,results)
