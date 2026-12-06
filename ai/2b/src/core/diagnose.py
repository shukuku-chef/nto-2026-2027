from pathlib import Path
import argparse,sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import score
p=argparse.ArgumentParser()
p.add_argument('prediction',type=Path)
args=p.parse_args()
data=pd.read_csv(args.prediction,dtype=str,keep_default_na=False).set_index('qid')
groups=pd.read_csv(root/'data/train_groups.csv',dtype=str).set_index('qid')['group']
gold=score.load_gold([str(root/'data/train.csv')])
rows=[]
for item in gold:
    if item['id'] not in data.index:continue
    r=data.loc[item['id']]
    row=score.score_item(item,{'answer':r.answer,'evidence':r.evidence.split()})
    row.update(group=groups[item['id']],fmt=item['answer_format'])
    rows.append(row)
df=pd.DataFrame(rows)
def metric(sub):
    return max(0,100*np.average(sub.s,weights=sub.w))
folds=[metric(df.iloc[va]) for _,va in GroupKFold(4).split(df,groups=df.group)]
print('N, groups, score, folds',len(df),df.group.nunique(),metric(df),folds)
agg=df.assign(ws=df.s*df.w).groupby('group')[['ws','w']].sum().to_numpy()
samples=np.random.default_rng(42).integers(0,len(agg),(2000,len(agg)))
totals=agg[samples].sum(axis=1)
print('Group bootstrap 95% CI',np.percentile(100*np.maximum(0,totals[:,0]/totals[:,1]),[2.5,97.5]))
for fmt,part in df.groupby('fmt'):
    print(fmt,'score',round(metric(part),2),'AP@5',round(np.average(part.e,weights=part.w),3),'coverage',round(part.grounded.mean(),3))
