"""Use --fit to rebuild the local checkpoint, or --input and --output for inference."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import joblib
import numpy as np
import pandas as pd
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'4'))
from cold_inference import apply
def inference(d,model):
    core=model['core']
    key=pd.Series(pd.MultiIndex.from_frame(d[core['identity']]).to_flat_index())
    count=key.map(model['counts']).fillna(0).to_numpy()
    adjusted=key.map(core['levels']).to_numpy()+core['slope']*d.month.to_numpy()-model['noise_variance']*(1+1/np.maximum(count,1))
    return np.where(count>0,np.round(np.exp(adjusted)/500)*500,apply(d,core))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fit',action='store_true')
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    artifact=folder/'rent_model.joblib'
    if args.fit:
        sys.path.insert(0,str(folder))
        from rent import train,test,fit,trial
        state=fit(train,'ridge=25')
        ids=pd.MultiIndex.from_frame(train[state['identity']]).to_flat_index()
        price=pd.Series(np.log(train.price)-train.month*state['slope'])
        g=price.groupby(ids)
        var=((price-g.transform('mean'))**2).sum()/(len(train)-g.ngroups)
        model=dict(core=state,counts=g.size(),noise_variance=var)
        joblib.dump(model,artifact,compress=3)
        p=inference(test,joblib.load(artifact))
        assert np.array_equal(p,trial(train,test,state,'median')[0])
        out=folder/'A_4_top2.csv'
        pd.DataFrame(dict(listing_id=test.listing_id,price=p)).to_csv(out,index=False)
        old=pd.read_csv(folder.parents[2]/'final/task_04.csv')
        config=dict(task=4,method='variance-adjusted conditional MAPE median for repeat apartments',version='top2',candidate_sha256=digest(out),model_sha256=digest(artifact),input_sha256=digest(folder.parents[2]/'data/4/train.csv'),variance=var,changed=int((p!=old.price.to_numpy()).sum()),rows=len(test),main_mape=float(pd.read_csv(folder/'rent_folds.csv').query("window=='main' and name=='median'").mape.mean()))
        (folder/'A_4_top2.json').write_text(json.dumps(config,indent=2))
    else:
        d=pd.read_csv(args.input)
        pd.DataFrame(dict(listing_id=d.listing_id,price=inference(d,joblib.load(artifact)))).to_csv(args.output,index=False,mode='x')
