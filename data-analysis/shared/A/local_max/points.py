from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,LeaveOneGroupOut
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'3'))
from solve import train,estimate
def features(d,p,name):
    x=np.linalg.norm(d[['x','y','z']].to_numpy()-p,axis=1)[:,None]
    return np.c_[x,d.brightness/8] if name=='QDA+яркость' else x
if __name__=='__main__':
    records=[]
    for split,folds in [('main',StratifiedKFold(5,shuffle=True,random_state=71).split(train,train.charge)),('color',LeaveOneGroupOut().split(train,train.charge,train.color))]:
        for idx,(a,b) in enumerate(folds):
            tr,va=train.iloc[a],train.iloc[b];state={}
            base=estimate(tr,va,'Радиальное расстояние',state)
            for mode in ['A_3_v1','QDA','QDA+яркость']:
                p=base
                if mode!='A_3_v1':
                    model=QuadraticDiscriminantAnalysis(reg_param=.25).fit(features(tr,state['center'],mode),tr.charge)
                    p=model.predict(features(va,state['center'],mode))
                records.append(dict(window=split,fold=idx,method=mode,n=len(va),correct=sum(p==va.charge)))
    d=pd.DataFrame(records);d.to_csv(folder/'points.csv',index=False);print(d.groupby(['window','method']).correct.sum())
