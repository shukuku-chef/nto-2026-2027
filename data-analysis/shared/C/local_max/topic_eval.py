import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'10'))
sys.path.insert(0,str(D.parent))
from common import inputs
from lexical import predict as fit_baseline
from sentence import base_scores
from topic_neural import fit,predict
import numpy as np
import joblib
import torch
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
WEIGHT=.30
def blend(old,new):
    return (1-WEIGHT)*(old-old.mean(1,keepdims=True))+WEIGHT*(new-new.mean(1,keepdims=True))
def train_fold(a,b):
    start=time.monotonic()
    linear=fit_baseline(a,b,return_state=True)
    old=base_scores(linear,b);del linear
    model=fit(a);new=predict(model,b)
    return old,new,time.monotonic()-start
def main():
    a,b,_=inputs(10)
    norm=a.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
    ids=np.argsort(a.id.to_numpy())
    folds={'group':list(StratifiedGroupKFold(4,shuffle=True,random_state=27).split(a,a.topic,norm)),
           'history':list(StratifiedKFold(5,shuffle=True,random_state=31415).split(a,a.topic)),
           'id_holdout':[(ids[:3200],ids[3200:])]}
    report={}
    for mode,splits in folds.items():
        rows=[]
        for i,(tr,va) in enumerate(splits):
            output=D/f'10_{mode}_{i}.npz'
            if output.exists():
                z=np.load(output);old,new=z['old'],z['new'];elapsed=0
            else:
                print('starting',mode,i,flush=True)
                old,new,elapsed=train_fold(a.iloc[tr],a.iloc[va])
                np.savez_compressed(output,old=old,new=new,id=a.iloc[va].id,y=a.iloc[va].topic)
            target=a.iloc[va].topic.to_numpy()
            y0=old.argmax(1);y1=blend(old,new).argmax(1)
            rows.append(dict(n=len(target),base=np.mean(y0==target),neural=np.mean(new.argmax(1)==target),blend=np.mean(y1==target),
                             wins=int(((y1==target)&(y0!=target)).sum()),losses=int(((y1!=target)&(y0==target)).sum()),
                             seconds=elapsed))
            print(mode,i,rows[-1],flush=True)
            report[mode]=rows
            (D/'10_validation.json').write_text(json.dumps(report,indent=2))
    def gain(mode):
        return np.array([v['blend']-v['base'] for v in report[mode]])
    viable=all(gain(k).mean()>=.002 and (gain(k)>0).sum()>len(gain(k))/2 for k in ['group','history'])
    viable &= gain('id_holdout')[0]>=0
    if viable:
        base=fit_baseline(a,b,return_state=True);trained=fit(a)
        state={'base':base,'network':trained,'weight':WEIGHT}
        joblib.dump(state,D/'10_model.joblib',compress=3)
        score=blend(base_scores(base,b),predict(trained,b))
        replay=joblib.load(D/'10_model.joblib')
        check=blend(base_scores(replay['base'],b),predict(replay['network'],b))
        assert np.array_equal(score.argmax(1),check.argmax(1))
        sample=b[['id']].copy();sample['topic']=score.argmax(1)
        sample.to_csv(D/'10.csv',index=False)
if __name__=='__main__':main()
