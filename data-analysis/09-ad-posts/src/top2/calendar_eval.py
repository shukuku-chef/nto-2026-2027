from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.metrics import roc_auc_score
from ad9 import old,D
from style_run import splits
from time_prior import fit,offsets,adjust

def evaluate():
    a=pd.read_csv(old.ROOT/'data/9/train.csv'); gy=old.norm(a).to_numpy();report={}
    for mode,folds in splits(a).items():
        rows=[]
        for i,(tr,va) in enumerate(folds):
            file=D/f'{mode}_{i}.npz';sf=D/f'style_{mode}_{i}.npz'
            if not file.exists() or not sf.exists():continue
            base=np.load(file); style=np.load(sf)
            assert np.array_equal(base['id'],style['id'])
            prior=fit(a.iloc[tr]);delta,_=offsets(prior,a.iloc[va])
            stack=base['cand']
            blended=.67*stack+.33*style['pred']
            unseen=~np.isin(gy[va],gy[tr]); y=base['y'];row={}
            options={'v2':base['v2'],'campaign':base['previous'],'stack':stack,'style_blend':blended,
                     'calendar_stack':adjust(stack,delta),'calendar_style':adjust(blended,delta)}
            for name,p in options.items():
                row[name]=roc_auc_score(y,p);row[name+'_unique']=roc_auc_score(y[unseen],p[unseen])
            rows.append(row)
        if rows:report[mode]=rows
    (D/'comparison.json').write_text(json.dumps(report,indent=2))
    print({k:{n:round(np.mean([r[n] for r in v]),6) for n in ('v2','campaign','stack','style_blend','calendar_stack','calendar_style')} for k,v in report.items()})
    return report
if __name__=='__main__':evaluate()
