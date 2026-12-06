"""Measure a proposed change on the same questions, resampling whole stories."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def evaluate(data, old, new):
    sys.path.insert(0,str(data))
    import score
    def load(p):
        f=pd.read_csv(p,dtype=str,keep_default_na=False).set_index("qid")
        assert f.index.is_unique
        return f
    labels=score.load_gold([str(data/"train.csv")])
    keys=[g["id"] for g in labels]
    groups=load(data/"train_groups.csv").group
    scores=[]
    for path in (old,new):
        frame=load(path)
        assert list(frame.index)==keys and list(frame.columns)==["answer","evidence"]
        scores.append([score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                       for k,g in zip(keys,labels)])
    before,after=scores
    rows=pd.DataFrame(dict(story=groups.loc[keys].to_list(),level=[g["level"] for g in labels],
                           fmt=[g["answer_format"] for g in labels],w=[r["w"] for r in before],
                           before=[r["s"] for r in before],after=[r["s"] for r in after]))
    denom=rows.w.sum()
    def compare(z):
        old_s=np.average(z.before,weights=z.w)*100; new_s=np.average(z.after,weights=z.w)*100
        delta=(z.after-z.before)*z.w
        sums=z.assign(delta=delta).groupby("story")[["w","delta"]].sum().to_numpy()
        draws=np.random.default_rng(42).integers(len(sums),size=(4000,len(sums)))
        sample=sums[draws].sum(1)
        return dict(n=len(z),stories=len(sums),old=float(old_s),new=float(new_s),
                    delta=float(new_s-old_s),whole_score_points=float(delta.sum()*100/denom),
                    ci=(100*np.quantile(sample[:,1]/sample[:,0],[.025,.975])).tolist(),
                    improved=int((delta>0).sum()),worsened=int((delta<0).sum()))
    result={"all":compare(rows),"medium+heavy":compare(rows[rows.level.isin(["medium","heavy"])])}
    result.update({k:compare(z) for k,z in rows.groupby("level")})
    result.update({f"{k}/{f}":compare(z) for (k,f),z in rows.groupby(["level","fmt"])})
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("data","old","new","output"):p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data,args.old,args.new),indent=2))
