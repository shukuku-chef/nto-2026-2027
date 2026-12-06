"""Smooth within-channel ad frequency in calendar time using only training labels."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import rankdata
def fit(frame):
    days=pd.to_datetime(frame.date).astype('int64').to_numpy()/86400e9
    y=frame.is_ad.to_numpy();prior=(1+y.sum())/(2+len(y))
    return dict(prior=prior,series={c:(days[ix],y[ix]) for c,ix in frame.reset_index(drop=True).groupby('channel').indices.items()})
def offsets(state,q,past_only=False,purge=0):
    days=pd.to_datetime(q.date).astype('int64').to_numpy()/86400e9
    loc=[];confidence=[]
    for channel,t in zip(q.channel,days):
        if channel not in state['series']:
            loc.append(0.);confidence.append(0.);continue
        dates,marks=state['series'][channel]
        distance=np.abs(t-dates)
        keep=(distance>=purge)
        if past_only: keep&=dates<t
        dates,marks,distance=dates[keep],marks[keep],distance[keep]
        if len(dates)==0:
            loc.append(0.);confidence.append(0.);continue
        p0=(4*state['prior']+marks.sum())/(len(marks)+4)
        scores=[];cred=[]
        for width,reg in [(8.,2.8),(28.,4.),(75.,6.)]:
            influence=np.exp(-distance/width)
            total=influence.sum()
            pct=(reg*p0+np.dot(influence,marks))/(reg+total)
            scores.append(logit(pct)-logit(p0))
            cred.append(total/(total+reg))
        strength=np.exp(-max(0,distance.min()-7)/35)
        loc.append(strength*np.dot([.38,.42,.20],scores))
        confidence.append(strength*np.mean(cred))
    return np.array(loc),np.array(confidence)
def adjust(pred,offset,coefficient=.34):
    rank=rankdata(pred)/(len(pred)+1)
    return expit(logit(rank)+coefficient*np.clip(offset,-2.8,2.8))
