import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix

def design(d,state):
    groups=state['groups']
    area=d.area_m2.to_numpy()
    nums=np.column_stack([np.log(area/50),d.rooms-2,d.floor==1,d.floor==d.floors_total,(d.floor-5)/10,(d.floors_total-12)/10,d.balcony,(d.metro_min-12)/10,(d.year_built-1990)/20])
    if state['curve']:
        nums=np.column_stack([nums,np.clip((area-50)/50,-.5,1)**2,(d.floor>4)&(d.floors_total<=5),np.maximum(d.metro_min-12,0)/10,np.maximum(d.year_built-1990,0)/20])
    sparse=[csr_matrix(nums)]
    cats=state['encoder'].transform(d[['district','renovation','house_id']]).tocsr()
    sparse.append(cats.multiply(state['weights']))
    if groups:
        cross=state['local_encoder'].transform(local_keys(d))
        sparse.append(cross*state['local_scale'])
    return hstack(sparse).tocsr()

def local_keys(d):
    return pd.DataFrame({'hr':d.house_id+'_'+d.rooms.astype(str),'hf':d.house_id+'_'+d.floor.astype(str),'hrv':d.house_id+'_'+d.renovation})

def apply(d,state):
    m=d.month.to_numpy()
    ids=pd.MultiIndex.from_frame(d[state['identity']]).to_flat_index()
    previous=pd.Series(ids).map(state['levels']).to_numpy()
    cold=state['model'].predict(design(d,state))+.75*np.log(d.area_m2/50).to_numpy()+state['bias']
    return (np.exp(np.where(np.isfinite(previous),previous,cold)+state['slope']*m)/500).round()*500

