"""Combine P(marked) and inferred P(ad | unmarked), preserving evidence of marking."""
import numpy as np
from scipy.special import expit,logit
from scipy.stats import rankdata
def posterior_union(base,p,e,positive_rate):
    logits=2*logit(rankdata(base)/(len(base)+1))
    # Official training prevalence sets the intercept; this uses no evaluation labels.
    lo,hi=-20.,20.
    for _ in range(45):
        mid=(lo+hi)/2
        if expit(logits+mid).mean()<positive_rate:lo=mid
        else:hi=mid
    marked=expit(logits+(lo+hi)/2)
    hidden=np.clip(p*(1-e)/(1-p*e),0,1)
    return marked+(1-marked)*.60*hidden
