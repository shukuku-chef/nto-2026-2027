from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.metrics import roc_auc_score
from ad9 import old,numeric,D
from channel_style import matrices,build,predict_style
def splits(a):
    folds=old.plans(a);del folds['thinned'];d=pd.to_datetime(a.date)
    chosen=sorted(a.channel.unique())[2::4]
    folds['late_unseen']=[(np.flatnonzero(~a.channel.isin(chosen)&(d<'2024-06-01')),np.flatnonzero(a.channel.isin(chosen)&(d>='2024-06-01')))]
    return folds
def main():
    a=pd.read_csv(old.ROOT/'data/9/train.csv')
    raw=matrices(a);z=numeric(a);group=old.norm(a).to_numpy();report={}
    for mode,folds in splits(a).items():
        rows=[]
        for i,(tr,va) in enumerate(folds):
            file=D/f'style_{mode}_{i}.npz'
            if file.exists():pred=np.load(file)['pred']
            else:
                model=build(a.iloc[tr],[m[tr] for m in raw],z[tr])
                pred=predict_style(model,[m[va] for m in raw],z[va],a.iloc[va])
                np.savez_compressed(file,pred=pred,id=a.iloc[va].id)
                del model
            basefile=D/f'{mode}_{i}.npz'; rowscores={'style':pred}
            if basefile.exists():
                with np.load(basefile) as other:
                    assert np.array_equal(other['id'],a.iloc[va].id)
                    rowscores.update({'stack':other['cand'],'campaign':other['previous'],
                        'style blend':.67*other['cand']+.33*pred,
                        'style emphasis':.46*other['previous']+.29*other['standalone']+.25*pred})
            unseen=~np.isin(group[va],group[tr]); y=a.is_ad.to_numpy()[va]
            row={k:roc_auc_score(y,v) for k,v in rowscores.items()}
            row.update({k+'_unique':roc_auc_score(y[unseen],v[unseen]) for k,v in rowscores.items()})
            rows.append(row);report[mode]=rows;print(mode,i,row,flush=True)
            (D/'style_cv.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
