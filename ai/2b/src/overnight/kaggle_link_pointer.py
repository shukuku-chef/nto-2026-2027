"""Combine publication links with order-balanced yes/no evidence on disjoint edits."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
src=Path('/kaggle/input');dst=Path('/kaggle/working')
data=next(src.rglob('qwen-nf4')).parent/'data'
sys.path.insert(0,str(data))
import score,submission
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
base='yesno-routed-merged';first='corpus-link-nested';second='counterbalanced-merged'
dates=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id']).set_index('post_id').date.astype(str)
groups=read(data/'train_groups.csv').group
report={}
for part,s in [('train','-oof'),('test','')]:
    rows=read(data/f'{part}.csv')
    old,links,pointer=[read(next(src.rglob(f'{name}{s}.csv'))) for name in (base,first,second)]
    assert all(f.index.equals(rows.index) for f in (old,links,pointer))
    assert old.answer.equals(links.answer)
    change=pointer.ne(old).any(axis=1)
    assert rows.loc[change,'answer_format'].eq('yesno').all()
    result=links.copy()
    result.loc[change]=pointer.loc[change]
    p=dst/f'link-pointer{s}.csv';result.to_csv(p)
    assert not submission.validate_rows(submission.read_csv(p,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{part}.csv',['qid','answer_format']),set(dates.index))
    assert all(dates.at[int(pid)]<=rows.at[k,'asked_at'] for k,r in result.iterrows() for pid in r.evidence.split())
    if part=='test':assert read(p).index.equals(read(data/'sample_submission.csv').index)
    report[part]=dict(n=len(rows),overlap=int((change & links.ne(old).any(axis=1)).sum()),changed=int(result.ne(links).any(axis=1).sum()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    if part=='train':
        labels=score.load_gold([str(data/'train.csv')])
        def grade(f):
            return [score.score_item(g,{'answer':f.at[g['id'],'answer'],'evidence':f.at[g['id'],'evidence'].split()}) for g in labels]
        a,b=grade(links),grade(result)
        w=np.array([v['w'] for v in a]);delta=np.array([y['s']-x['s'] for x,y in zip(a,b)])
        z=pd.DataFrame({'weight':w,'gain':w*delta},index=[v['qid'] for v in a]).groupby(groups).sum().to_numpy()
        boot=z[np.random.default_rng(42).integers(len(z),size=(4000,len(z)))].sum(1)
        report.update(base=score.total(a),score=score.total(b),ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist())
(dst/'link-pointer-metrics.json').write_text(json.dumps(report,indent=2))
