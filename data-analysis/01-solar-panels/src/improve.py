from solve import train,test,sample,factors,estimate
from report import publish_v2
import numpy as np
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

def alternative(tr,va,mode):
    y=tr.energy_kwh.to_numpy()
    cached={id(df): factors(df) for df in (tr,va)}
    def forward(df,p):
        day,h,c,t,k,s=cached[id(df)]
        dec=p[2]*np.cos(2*np.pi*(day-p[0])/365)
        angle=(h-p[1])*np.pi/12
        sun=np.maximum(0,np.sin(p[3])*np.sin(dec)+np.cos(p[3])*np.cos(dec)*np.cos(angle))
        if 'daylight' in mode:
            half=np.arccos(-np.tan(p[3])*np.tan(dec))
            sun=np.cos(p[3]-dec)*np.maximum(0,np.cos(np.minimum(abs(angle)/half,1)*np.pi/2))
        temp=t-15 if 'hot' not in mode else np.maximum(0,t-p[14])
        return k*sun**p[4]*(1-p[5]*c**p[6])*(1+p[7]*temp)*p[8:14][s]
    p=np.r_[172,12,.41,.97,1,.75,1,0,np.ones(6),15]
    low=np.r_[150,10,.2,.6,.5,.2,.4,-.02,np.full(6,.5),0]
    high=np.r_[190,14,.65,1.3,2.5,1,4,.02,np.full(6,2.),28]
    scale=np.full(len(y),.15)
    for i in range(3):
        fit=least_squares(lambda q:(forward(tr,q)-y)/scale,p,bounds=(low,high),loss='soft_l1',f_scale=1)
        p=fit.x
        scale=.025+.06*forward(tr,p)
    return forward(va,p)
if __name__=='__main__':
    scores={m:[] for m in ('v1','weighted','weighted hot','daylight','daylight hot')}
    for a,b in GroupKFold(5).split(train,groups=train.date):
        for m in scores:
            tr,va=train.iloc[a],train.iloc[b]
            p=estimate(tr,va,'sun') if m=='v1' else alternative(tr,va,m)
            scores[m].append(np.mean(abs(p-va.energy_kwh)))
    for m,s in scores.items(): print(m,np.round(s,6),np.mean(s))
    chosen=min(scores,key=lambda m:np.mean(scores[m]))
    if chosen!='v1':
        publish_v2(1,sample,alternative(train,test,chosen),'MAE',scores,chosen,'Вес наблюдения учитывает рост абсолютного разброса с выработкой. Порог температурной поправки и форма сезонного хода сравниваются на групповых фолдах по дате.')
