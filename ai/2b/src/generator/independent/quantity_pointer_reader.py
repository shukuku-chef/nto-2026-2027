"""Read numeric questions by selecting source-bound operands and evaluating the operation."""

from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

from calendar_slots import INPUT, api, model_server
from isolated_reader_vote import pairwise_ci
from isolated_structured_reader import execute, extract, packed_excerpt, quantities, read
from train_structured_reader import cloud_fold


OUT = Path("/kaggle/working/quantity-pointer-reader")
TIME_UNITS = re.compile(r"\b(?:дн\w*|день|сут\w*|недел\w*|месяц\w*|лет|год\w*)\b",re.I)
PROTOCOL = ('Вычисли ответ только по приведённым публикациям. Выбери обозначения операндов из строк под каждой '
            'публикацией. Верни JSON {"op":"literal","operands":["1n1"]}. '
            'literal означает одно указанное число. Для двух чисел допустимы add, sub, ratio, increase. '
            'Для интервала между датами допустимы days, weeks, months, years. '
            'Указывай операнды в нужном порядке. Если доказательства нет, верни пустой список операндов.')


def describe(row,documents,dates):
    pointers={}
    lines=[]
    allow_dates=bool(TIME_UNITS.search(row.unit))
    for i,(pid,day,text) in enumerate(documents,1):
        labels=[]
        values=sorted(v for v in quantities(text) if math.isfinite(v))
        if len(values)>8:
            values=values[:4]+values[-4:]
        for j,value in enumerate(values,1):
            key=f"{i}n{j}"
            pointers[key]=(pid,value)
            labels.append(f"{key}={value:.10g}")
        if allow_dates:
            found=[day]
            for value,_,kind in dates(text.lower(),day):
                if kind<=3 and value not in found:
                    found.append(value)
                if len(found)==3:
                    break
            for j,value in enumerate(found,1):
                key=f"{i}d{j}"
                pointers[key]=(pid,value.isoformat())
                labels.append(f"{key}={value.isoformat()}")
        lines.append(f"[{i}] {day.isoformat()} {text}\n"+", ".join(labels))
    prompt=("<|im_start|>system\n"+PROTOCOL+"<|im_end|>\n<|im_start|>user\n"+
        f"Дата вопроса {row.asked_at}\nВопрос {row.question}\nЕдиница ответа {row.unit or 'число'}\n"+
        "\n".join(lines)+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return prompt,pointers


def decode(raw,pointers,unit,score):
    answer=extract(raw)
    operands=answer.get("operands",[])
    op=answer.get("op")
    if not isinstance(operands,list) or not all(isinstance(key,str) and key in pointers for key in operands):
        return None
    if len(set(operands))!=len(operands):
        return None
    sources=list(dict.fromkeys(pointers[key][0] for key in operands))
    values=[pointers[key][1] for key in operands]
    numbers={value for value in values if isinstance(value,float)}
    days={date.fromisoformat(value) for value in values if isinstance(value,str)}
    if op=="literal" and len(values)==1 and numbers:
        result=values[0]
    elif op in ("add","sub","ratio","increase","days","weeks","months","years"):
        result=execute(op,values,numbers,days,score,unit,exact=True)
    else:
        return None
    if result is None or not math.isfinite(result):
        return None
    return format(result,".10g")," ".join(map(str,sources))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path[:0]=[str(data),str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    import submission
    from quantities import dates
    from units import normalize_unit

    fold=cloud_fold("fold-0")
    questions=read(fold/"held-questions.csv")
    selected=questions.loc[questions.answer_format=="number"]
    ranks=json.loads((fold/"context-ranks.json").read_text())["cover-all"]
    assert len(questions)==200 and len(selected)==82 and set(questions.index)==set(ranks)
    shadow=read(next(INPUT.rglob("shadow-trained.csv"))).loc[questions.index]
    proposals=shadow.copy()
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    pub={pid:date.fromisoformat(str(value)) for pid,value in posts.date.items()}
    bodies=posts.text.to_dict()
    server=model_server(context=8192,cuda=False)
    errors=0
    try:
        with (OUT/"generations.jsonl").open("w") as log:
            for i,row in enumerate(selected.itertuples(),1):
                row=row._replace(unit=normalize_unit(row.unit))
                pids=ranks[row.Index][:64]
                docs=[(pid,pub[pid],packed_excerpt(row,bodies[pid],j)) for j,pid in enumerate(pids)]
                assert all(day<=date.fromisoformat(row.asked_at) for _,day,_ in docs)
                prompt,pointers=describe(row,docs,dates)
                try:
                    response=api("/completion",dict(prompt=prompt,n_predict=64,temperature=.05,
                                                   seed=42,cache_prompt=True,stop=["<|im_end|>"]))
                    raw=response.get("content","")
                except (OSError,ValueError):
                    raw=""
                    errors+=1
                result=decode(raw,pointers,row.unit,score)
                if result:
                    proposals.loc[row.Index]=result
                log.write(json.dumps(dict(qid=row.Index,response=raw,candidates=pids,prediction=result),
                                     ensure_ascii=False)+"\n")
                log.flush()
                if i%10==0 or i==len(selected):
                    print("Read numeric questions",i,"of",len(selected),flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    (OUT/"held-questions.csv").write_bytes((fold/"held-questions.csv").read_bytes())
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in questions.index}
    groups=read(data/"train_groups.csv")["group"]
    metrics=dict(questions=len(questions),numeric=len(selected),inference_errors=errors,variants={})
    baseline=None
    for name,pred in (("shadow",shadow),("pointer",proposals)):
        path=OUT/f"{name}.csv"
        pred.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(OUT/"held-questions.csv",["qid","answer_format"]),set(bodies))
        assert all(pub[int(pid)]<=date.fromisoformat(questions.at[key,"asked_at"])
                   for key,row in pred.iterrows() for pid in row.evidence.split())
        grades={key:score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
                for key,item in gold.items()}
        if baseline is None:
            baseline=grades
        metrics["variants"][name]=dict(S=score.total(list(grades.values())),
            numeric_S=score.total([grades[key] for key in selected.index]),
            paired_ci95=pairwise_ci(baseline,grades,groups),
            changes=int((pred!=shadow).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    run()
