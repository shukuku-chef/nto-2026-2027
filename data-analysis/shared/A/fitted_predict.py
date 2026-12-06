"""Inference from fitted local contest models. Usage: python fitted_predict.py TASK INPUT.csv OUTPUT.csv."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack

def rental_design(d,enc,variant):
    n=np.column_stack([np.log(d.area_m2),d.area_m2/50,d.rooms,d.floor==1,d.floor==d.floors_total,d.floor/10,d.floors_total/10,d.balcony,d.metro_min/10,(d.year_built-1980)/20])
    if variant=='Взаимодействия':
        n=np.column_stack([n,d.balcony*np.log(d.area_m2),d.rooms*d.area_m2/100,(d.renovation=='евро')*np.log(d.area_m2)])
    return hstack([csr_matrix(n),enc.transform(d[['district','renovation','house_id']])]).tocsr()

def infer(task,d,state):
    if task==1:
        p=state['parameters']
        day=pd.to_datetime(d.date).dt.dayofyear.to_numpy()
        dec=p[2]*np.cos(2*np.pi*(day-p[0])/365)
        angle=(d.hour.to_numpy()-p[1])*np.pi/12
        sun=np.maximum(0,np.sin(p[3])*np.sin(dec)+np.cos(p[3])*np.cos(dec)*np.cos(angle))
        c=d.cloud_cover.to_numpy()/100
        site=d.site_id.str[1:].astype(int).to_numpy()-1
        return d.capacity_kw.to_numpy()*sun**p[4]*(1-p[5]*c**p[6])*(1+p[7]*(d.temp_c.to_numpy()-15))*p[8:14][site]
    if task==3:
        distances=np.linalg.norm(d[['x','y','z']].to_numpy()-state['center'],axis=1)[:,None]
        return state['classifier'].predict(distances)
    if task==4:
        key=pd.MultiIndex.from_frame(d[state['identity']]).to_flat_index()
        remembered=pd.Series(key).map(state['levels']).to_numpy()+state['slope']*d.month.to_numpy()
        design=rental_design(d,state['encoder'],state['variant'])
        other=state['ridge'].predict(design)+state['bias']+state['slope']*d.month.to_numpy()
        return (np.exp(np.where(np.isfinite(remembered),remembered,other))/500).round()*500
    key=d.key.str.split('_',n=1,expand=True)
    date=pd.to_datetime(key[1])
    closed=date<pd.to_datetime(key[0].map(state['opened']))
    revenue=np.where(date.dt.weekday>=5,key[0].map(state['weekend']),key[0].map(state['weekday']))
    return np.where(closed,0,revenue).round(2)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',type=int,choices=[1,3,4,7])
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    data=pd.read_csv(args.input)
    model=joblib.load(Path(__file__).parent/str(args.task)/'model.joblib')
    pred=infer(args.task,data,model)
    assert np.isfinite(pred).all()
    cols={1:('id','energy_kwh'),3:('id','charge'),4:('listing_id','price'),7:('key','revenue')}
    key,target=cols[args.task]
    out=pd.DataFrame({key:data[key],target:pred})
    # Exclusive creation protects existing output files.
    out.to_csv(args.output,index=False,mode='x')
