"""Score paired predictions and bootstrap the difference by story."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
data = here/'data'
sys.path.insert(0,str(data))
import score

def read(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')
    assert frame.index.is_unique
    return frame

def compare(left,right):
    a,b = read(left),read(right)
    gold = score.load_gold([str(data/'train.csv')])
    groups = read(data/'train_groups.csv')
    rows = []
    for g in gold:
        q = g['id']
        if q not in a.index or q not in b.index:
            continue
        def value(frame):
            r = frame.loc[q]
            return score.score_item(g,{'answer':r.answer,'evidence':r.evidence.split()})['s']
        rows.append((groups.at[q,'group'],g['_w'],value(a),value(b),g['answer_format']))
    frame = pd.DataFrame(rows,columns=['group','weight','old','new','format'])
    def scores(x):
        return 100*np.average(x[['old','new']],weights=x.weight,axis=0)
    print('n',len(frame),'stories',frame.group.nunique(),'scores',scores(frame))
    values = frame.assign(diff=frame.weight*(frame.new-frame.old)).groupby('group')[['diff','weight']].sum().to_numpy()
    idx = np.random.default_rng(42).integers(len(values),size=(3000,len(values)))
    sums = values[idx].sum(1)
    print('paired 95%',np.round(np.quantile(100*sums[:,0]/sums[:,1],[.025,.975]),3))
    for name,part in frame.groupby('format'):
        print(name,len(part),scores(part).round(2))

if __name__=='__main__':
    compare(*sys.argv[1:])
