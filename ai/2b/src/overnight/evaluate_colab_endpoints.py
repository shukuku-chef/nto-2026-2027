"""Rebuild durations from pairs of posts selected in Colab."""
from datetime import date
from itertools import product
import argparse
import json
from pathlib import Path
import time

import numpy as np

from compare import compare, read, score

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('download_dir',type=Path)
parser.add_argument('--after',type=float,required=True)
args=parser.parse_args()
base=read(root/'checks/colab-endpoints-base.csv')
expected={f'{qid}-{side}' for qid in base.index for side in range(2)}


def load():
    for path in sorted(args.download_dir.glob('nto2b-endpoint-posterior*.json')):
        try:
            if path.stat().st_mtime<args.after:
                continue
            data=json.loads(path.read_text())
        except (OSError,ValueError):
            continue
        if data.keys()==expected:
            return data


scores=load()
while scores is None:
    time.sleep(40)
    scores=load()

from interval_pool import by_id, dates, duration, train

out=base.copy()
for qid,row in base.iterrows():
    question=train.loc[qid]
    asked=date.fromisoformat(question.asked_at)
    combinations=[]
    for left,right in product(scores[f'{qid}-0'],scores[f'{qid}-1']):
        a,b=[date.fromisoformat(r['date']) for r in (left,right)]
        p1,p2=[int(r['evidence']) for r in (left,right)]
        assert all(p in by_id for p in (p1,p2)) and a<=asked and b<=asked
        assert str(dates[by_id.get_loc(p1)])==a.isoformat() and str(dates[by_id.get_loc(p2)])==b.isoformat()
        if b>a:
            val=duration(a,b,question.unit)
            combinations.append((val,left['logit']+right['logit'],p1,p2))
    if not combinations:
        continue
    score_logits=np.array([v[1] for v in combinations])
    mass=np.exp(score_logits-score_logits.max())
    mass/=mass.sum()
    possible=np.array([v[0] for v in combinations],dtype='float64')
    options=np.unique(possible)
    agreement=np.abs(options[:,None]-possible)<=.01*np.abs(possible)
    total=agreement@mass
    winner=int(total.argmax())
    baseline=score.norm(row.answer,'number')[0]
    prior=sum(m for m,v in zip(mass,possible) if score.correct(float(v),baseline,'number'))
    if total[winner]<.42 or total[winner]-prior<.15:
        continue
    i=int(np.where(agreement[winner],mass,-1).argmax())
    _,_,a,b=combinations[i]
    witnesses=list(dict.fromkeys([str(a),str(b),*row.evidence.split()]))[:5]
    out.loc[qid]=[str(int(options[winner])),' '.join(witnesses)]
target=root/'checks/colab-endpoints-proof.csv'
out.to_csv(target)
compare(root/'checks/colab-endpoints-base.csv',target)
metric=score.run(str(target),[str(root/'data/train.csv')],subset=True)[1]
metric['level']={k:(float(v) if np.isfinite(v) else None) for k,v in metric['level'].items()}
report={'rows':len(out),'changed':int(out.answer.ne(base.answer).sum()),'metric':metric}
(root/'checks/colab-endpoints-proof-metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print(report,flush=True)
