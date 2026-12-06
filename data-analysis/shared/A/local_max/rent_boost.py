"""Nonlinear cold-start model, trained once per unique historical apartment."""
from rent import folder,train,test,sample,fit,apply,identity
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder

def fields(d,state):
    # Train-only group statistics exclude the query unit during model fitting.
    area=d.area_m2.to_numpy()
    keys=pd.MultiIndex.from_frame(d[identity]).to_flat_index()
    prior=pd.Series(keys).map(state['levels']).to_numpy()-0.75*np.log(area/50)
    def location(column,strength):
        stat=state[column]
        n=d[column].map(stat['count']).fillna(0).to_numpy()
        total=d[column].map(stat['sum']).fillna(0).to_numpy()
        ns=n-np.isfinite(prior);tot=total-np.nan_to_num(prior)
        return (tot+strength*state['global'])/(ns+strength)
    return np.column_stack([area,np.log(area/50),d.rooms,d.floor,d.floors_total,d.floor==1,d.floor==d.floors_total,d.metro_min,d.year_built,d.balcony,location('house_id',20),location('district',8),state['encoder'].transform(d[['district','renovation']])])
def train_boost(tr,base,loss):
    flat=tr.drop_duplicates(identity).copy()
    keys=pd.MultiIndex.from_frame(flat[identity]).to_flat_index()
    y=pd.Series(keys).map(base['levels']).to_numpy()-.75*np.log(flat.area_m2.to_numpy()/50)
    state=dict(levels=base['levels'],encoder=OneHotEncoder(sparse_output=False,handle_unknown='ignore').fit(flat[['district','renovation']]))
    state['global']=y.mean()
    for col in ['house_id','district']:
        state[col]=flat.assign(y=y).groupby(col).y.agg(['count','sum'])
    model=HistGradientBoostingRegressor(loss=loss,max_iter=150,max_leaf_nodes=7,min_samples_leaf=24,learning_rate=.045,l2_regularization=7,random_state=2026,early_stopping=False)
    weights=np.exp(-(y-y.mean()))
    model.fit(fields(flat,state),y,sample_weight=weights)
    state['model']=model
    return state
def predict(va,state,base):
    offset=.75*np.log(va.area_m2/50).to_numpy()+base['slope']*va.month.to_numpy()
    return np.exp(state['model'].predict(fields(va,state))+offset)
if __name__=='__main__':
    records=[]
    windows={'main':[(6,6),(9,6),(12,6)],'late':[(15,3)],'stress':[(4,3),(7,3),(10,3),(13,3),(16,2)],'early':[(3,3)]}
    for group,intervals in windows.items():
        for end,h in intervals:
            tr=train[train.month<=end];va=train[train.month.between(end+1,end+h)]
            base=fit(tr,'ridge=25');ref=apply(va,base)
            known=pd.MultiIndex.from_frame(va[identity]).isin(pd.MultiIndex.from_frame(tr[identity]))
            for loss in ['base','absolute_error','squared_error']:
                raw=ref if loss=='base' else predict(va,train_boost(tr,base,loss),base)
                for weight in [1] if loss=='base' else [.35,1]:
                    forecast=np.where(known,ref,np.round(((1-weight)*ref+weight*raw)/500)*500)
                    assert np.array_equal(forecast[known],ref[known])
                    err=np.abs(forecast/va.price.to_numpy()-1)
                    records.append(dict(window=group,end=end,h=h,method=loss if loss=='base' else f'{loss}:{weight}',all=err.mean(),cold=err[~known].mean(),repeat=err[known].mean(),n_cold=sum(~known)))
    d=pd.DataFrame(records);d.to_csv(folder/'rent_boost_scores.csv',index=False)
    print(d.groupby(['window','method'])[['all','cold','repeat']].mean().round(7))
