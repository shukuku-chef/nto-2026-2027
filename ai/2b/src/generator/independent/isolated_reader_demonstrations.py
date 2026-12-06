"""Find related demonstrations from the permitted training stories."""

from datetime import date
from itertools import permutations
import json

import numpy as np
import pandas as pd


def example(row,bodies,times,score,dates,excerpts,quantities,execute):
    cutoff=date.fromisoformat(row.asked_at)
    refs=[int(p) for p in row.evidence.split() if times[int(p)]<=cutoff][:2]
    answer,valid=score.norm(row.answer,row.answer_format)
    if not valid or answer=="skip":
        return None
    passages=[excerpts(row.question,bodies[p],row.answer_format)[:190] for p in refs]
    proof=dict(answer=row.answer,citations=list(range(1,len(refs)+1)),op="literal",operands=[])
    if answer=="no_info":
        refs,passages=[],[]
        proof["citations"]=[]
    elif not refs:
        return None
    possible={x for p,text in zip(refs,passages) for x,_,kind in dates(text.lower(),times[p]) if kind<=3}
    if row.answer_format=="date" and answer!="no_info" and answer not in {x.isoformat() for x in possible}:
        return None
    if row.answer_format=="number" and isinstance(answer,float):
        atoms={x for text in passages for x in quantities(text)}
        if not any(score.correct(x,answer,"number") for x in atoms):
            derivations=set()
            for operation in ("add","sub","ratio","increase"):
                for a,b in permutations(sorted(atoms)[:24],2):
                    result=execute(operation,[a,b],atoms,possible,score,row.unit)
                    if result is not None and score.correct(result,answer,"number"):
                        values=tuple(sorted((a,b))) if operation in ("add","sub") else (a,b)
                        derivations.add((operation,values))
            for operation in ("days","weeks","months","years"):
                for a,b in zip(sorted(possible),sorted(possible)[1:]):
                    values=(a.isoformat(),b.isoformat())
                    result=execute(operation,list(values),atoms,possible,score,row.unit)
                    if result is not None and score.correct(result,answer,"number"):
                        derivations.add((operation,values))
            if len(derivations)!=1:
                return None
            proof["op"],proof["operands"]=next(iter(derivations))
    lines=[f"Пример. Дата вопроса {row.asked_at}",row.question]
    if row.unit:
        lines.append(f"Единицы {row.unit}")
    if row.answer_format=="choice":
        lines.extend(json.loads(row.options))
    lines.extend(f"[{i+1}] {times[p].isoformat()} {text}" for i,(p,text) in enumerate(zip(refs,passages)))
    lines.append("Ответ "+json.dumps(proof,ensure_ascii=False))
    return "\n".join(lines)


def pick_demonstrations(input_path,data,fit,held,bodies,times,score,dates,excerpts,quantities,execute):
    full=pd.read_csv(data/"train.csv",usecols=["qid"],dtype=str).qid.tolist()
    locator={key:i for i,key in enumerate(full)}
    groups=pd.read_csv(data/"train_groups.csv",dtype=str).set_index("qid").group
    assert len(fit)==600 and len(held)==200 and set(groups.loc[fit.index]).isdisjoint(groups.loc[held.index])
    frozen=np.load(next(input_path.rglob("archive-vectors.npy")),mmap_mode="r")
    prepared={}
    for row in fit.itertuples():
        demonstration=example(row,bodies,times,score,dates,excerpts,quantities,execute)
        if demonstration:
            prepared[row.Index]=demonstration
    result={}
    for key,row in held.iterrows():
        eligible=[i for i in prepared if fit.at[i,"answer_format"]==row.answer_format]
        if not eligible:
            continue
        preference=np.asarray([.04*(fit.at[i,"unit"]==row.unit) for i in eligible])
        affinity=frozen[[locator[i] for i in eligible]]@frozen[locator[key]]+preference
        best=eligible[int(affinity.argmax())]
        result[key]=[prepared[best]]
    print("Available training demonstrations",len(prepared),"used for",len(result),flush=True)
    return result
