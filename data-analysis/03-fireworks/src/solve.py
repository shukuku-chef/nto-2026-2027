from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report import ROOT, publish
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import least_squares

data=ROOT/'data/3'
train,test,sample=[pd.read_csv(data/f'{f}.csv') for f in ('train','test','sample_submission')]
def estimate(tr,va,method,state=None):
    xyz=['x','y','z']
    x=tr[xyz].to_numpy()
    v=va[xyz].to_numpy()
    y=tr.charge.to_numpy()
    if method=='Ближайшие соседи':
        return KNeighborsClassifier(n_neighbors=5).fit(x,y).predict(v)
    def residual(p):
        return np.linalg.norm(x-p[:3],axis=1)-p[3:][y]
    p=least_squares(residual,np.r_[x.mean(axis=0),[10,15,20]],loss='soft_l1').x
    def features(points):
        return np.linalg.norm(points-p[:3],axis=1)[:,None]
    classifier=LinearDiscriminantAnalysis().fit(features(x),y)
    if state is not None:
        state.update(center=p[:3],classifier=classifier)
    return classifier.predict(features(v))

if __name__=='__main__':
    methods={m:[] for m in ('Ближайшие соседи','Радиальное расстояние')}
    for a,b in StratifiedKFold(5,shuffle=True,random_state=71).split(train,train.charge):
        for m in methods:
            methods[m].append(np.mean(estimate(train.iloc[a],train.iloc[b],m)==train.iloc[b].charge))
    best=max(methods,key=lambda m:np.mean(methods[m]))
    assert sample.id.equals(test.id)
    publish(3,sample,estimate(train,test,best),'accuracy','Пять стратифицированных фолдов, seed 71. Центр и классификатор оценивались внутри каждого обучающего фолда',methods,'Для классификации облака точек используются три координаты. Центр найден по минимизации внутриклассового разброса расстояний, затем по расстоянию обучен линейный дискриминантный классификатор.',best)
