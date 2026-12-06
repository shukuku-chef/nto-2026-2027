"""Design matrices reproduced from the author's earlier counts solution."""
import numpy as np
import pandas as pd
from scipy.special import digamma
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import PoissonRegressor,Ridge
from sklearn.preprocessing import StandardScaler


def matrices(frame, a, state=None):
    x = pd.get_dummies(frame.drop(columns=["id"]), dtype=float)
    lg = np.log(x.pop("ethylene"))
    x["log_spots"] = np.log1p(x.spots)
    slope = Ridge(alpha=1).fit(x.iloc[a], lg.iloc[a]).coef_[x.columns.get_loc("temperature")]
    x["log_gas"] = lg - slope * (x.temperature - 4)
    nuisance = np.maximum(0, x.pop("temperature").to_numpy() - 5)
    x["warm"] = nuisance
    scale = StandardScaler().fit(x.iloc[a])
    if state is not None:
        state.update(slope=slope, scale=scale, columns=list(x.columns))
    train_design = scale.transform(x)
    x["warm"] = 0
    cold_design = scale.transform(x)
    # Remove size and cultivar differences before inferring maturity.
    covariates = x.filter(regex="^variety_|^storage_days$")
    measures = x[["firmness","brix","red_share","log_spots","log_gas"]]
    residual = measures - Ridge(alpha=1).fit(covariates.iloc[a], measures.iloc[a]).predict(covariates)
    norm = StandardScaler().fit(residual.iloc[a]).transform(residual)
    factors = FactorAnalysis(n_components=2, random_state=41, rotation="varimax").fit(norm[a]).transform(norm)
    f, g = factors.T
    extra = np.column_stack([f*f, g*g, f*g, np.abs(f), np.abs(g)])
    exposure = np.log1p(x.storage_days) - np.log1p(40)
    extra = np.column_stack([extra, f*exposure, g*exposure])
    extra = StandardScaler().fit(extra[a]).transform(extra)
    return train_design, cold_design, extra


def posterior(z,count,a,state=None):
    independent=np.delete(z,[6,-3,-1],axis=1)
    model=PoissonRegressor(alpha=.02,max_iter=500).fit(independent[a],count[a])
    mu=np.clip(model.predict(independent),.04,100.)
    disp=max(.02,np.sum((count[a]-mu[a])**2-mu[a])/np.sum(mu[a]**2))
    shape=1/disp
    if state is not None:
        state.update(poisson=model, shape=shape)
    rate=1+shape/mu
    return np.column_stack([(shape+count)/rate,digamma(shape+count)-np.log(rate)])


