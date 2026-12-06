from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from quantities import candidates,read

here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score
train=read(data/'train.csv')
found=read(here.parent/'arithmetic-dense-oof.csv')
timeline=read(here/'timeline-oof.csv')
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
rows=[]
for r in train.itertuples():
    if r.answer_format not in ('number','date'):continue
    ix=list(dict.fromkeys((found.at[r.Index,'evidence']+' '+timeline.at[r.Index,'evidence']).split()))[:8]
    label=score.norm(r.answer,r.answer_format)[0]
    recall=[]
    for ids in [ix,r.evidence.split()[:8]]:
        posts=[(cor.at[int(j),'text'],pd.Timestamp(cor.at[int(j),'date']).date()) for j in ids if str(cor.at[int(j),'date'])<=r.asked_at]
        keys,_=candidates(r,posts)
        recall.append(any(score.correct(score.norm(a,r.answer_format)[0],label,r.answer_format) for a in keys))
    rows.append([r.answer_format,r.unit,r.level,*recall])
f=pd.DataFrame(rows,columns=['format','unit','level','retrieved','annotated'])
print(f.groupby(['format','level'])[['retrieved','annotated']].mean().round(3))
print(f.groupby('unit').agg(n=('retrieved','size'),retrieved=('retrieved','mean'),annotated=('annotated','mean')).sort_values('n',ascending=False).head(12).round(3))
