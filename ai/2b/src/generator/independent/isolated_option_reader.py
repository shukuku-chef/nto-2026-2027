"""Use a local model to choose a supported answer from a frozen shortlist."""

from collections import Counter
from datetime import date
from hashlib import sha256
import io
from itertools import zip_longest
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

import pandas as pd

from calendar_slots import INPUT, api, model_server
from isolated_structured_reader import excerpts, read


OUT = Path("/kaggle/working/isolated-option-reader")
ADDITIONS = (
    ("isolated-program-semantic","semantic-direct.csv"),
    ("isolated-operand-retrieval","dense-quantity-direct.csv"),
    ("isolated-operand-retrieval","role-quantity-direct.csv"),
    ("isolated-date-roles","broad-roles-direct.csv"),
)
CLOSED = {"yesno":("yes","no"), "status":("done","promised","postponed","cancelled"),
          "choice":("a","b","c","d")}
LABELS = "ABCDEF"


def possibilities(row, pool, additions, broad, neighbors, score):
    support = {}
    reader_count = Counter()
    before = pool["shadow"]
    def normalized(answer):
        x,valid=score.norm(answer,row.answer_format)
        if not valid or x=="skip":
            return None
        if isinstance(x,float) and not math.isfinite(x):
            return None
        return format(x,".10g") if isinstance(x,float) else str(x)
    original=normalized(before["answer"])
    for raw,refs in pool["reader_pairs"][1:]:
        value=normalized(raw)
        if value is not None:
            support.setdefault(value,[]).append(list(refs))
            reader_count[value]+=1
    predicted=list(dict.fromkeys([a for raw,_ in additions if (a:=normalized(raw)) is not None]))
    for raw,refs in additions:
        value=normalized(raw)
        if value is not None:
            support.setdefault(value,[]).append(list(refs))
    if original is not None:
        support.setdefault(original,[]).insert(0,before["evidence"])
    if row.answer_format in CLOSED:
        answers=list(CLOSED[row.answer_format])+["no_info"]
    else:
        answers=list(dict.fromkeys([original,*predicted,*(a for a,_ in reader_count.most_common()),"no_info"]))
        answers=[a for a in answers if a is not None][:6]
    context=list(dict.fromkeys([*before["evidence"],*broad[:5],*neighbors[:3]]))
    options=[]
    for answer in answers:
        proposals=support.get(answer,[])
        refs=Counter()
        for citations in proposals:
            for rank,p in enumerate(citations):
                refs[p]+=1/(1+rank)
        evidence=list(dict.fromkeys([*(p for p,_ in refs.most_common()),*context]))[:5]
        if answer=="no_info":
            evidence=[]
        options.append(dict(answer=answer,evidence=evidence))
    return options


def select_prompt(row, options, docs):
    context=f"Вопрос на {row.asked_at}. {row.question}"
    if row.unit:
        context+=f" Единицы {row.unit}."
    if row.answer_format=="choice":
        context+="\n"+"\n".join(json.loads(row.options))
    marks={key:i+1 for i,(key,_,_) in enumerate(docs)}
    for label, choice in zip(LABELS,options):
        pointers=" ".join(str(marks[p]) for p in choice["evidence"][:2] if p in marks)
        context+=f"\nВариант {label}: {choice['answer']} ({pointers})"
    context+="\nСообщения\n"+"\n".join(f"[{marks[p]}] {day} {text}" for p,day,text in docs)
    return ("<|im_start|>system\nВыбери вариант, который отвечает на вопрос и подтверждается источниками. "
            "Различай дату новости и дату события. Для чисел проверь, что сравнивают нужные величины. "
            "Верни только букву варианта.<|im_end|>\n<|im_start|>user\n"+
            context+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def score_order(row,options,docs,tokens):
    ids=[tokens[x] for x in LABELS[:len(options)]]
    reply=api("/completion",dict(prompt=select_prompt(row,options,docs),n_predict=1,
                                 n_probs=len(ids),temperature=1,min_p=0,top_k=0,top_p=1,
                                 post_sampling_probs=True,cache_prompt=True,
                                 logit_bias=[[t,100.] for t in ids]))
    summary=reply["completion_probabilities"][0]["top_probs"]
    values={r["id"]:r["prob"] for r in summary}
    out=[float(values.get(t,0.)) for t in ids]
    total=sum(out)
    assert total>.98
    return [p/total for p in out]


def run(cuda=False,teacher=False):
    output=OUT.with_name(OUT.name+"-cuda") if cuda else OUT
    if teacher:
        output=OUT.with_name(OUT.name+"-teacher")
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score
    import submission

    pools=json.loads(next(INPUT.rglob("pools.json")).read_text())
    broad=json.loads(next(INPUT.rglob("rankings.json")).read_text())["temporal"]
    near=json.loads(next(INPUT.rglob("neighbors.json")).read_text())["several-anchors"]
    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        held_bytes=bundle.read("reference/2b/data/test.csv")
        questions=read(io.BytesIO(held_bytes))
    assert len(questions)==200 and "answer" not in questions.columns
    assert set(questions.index)==set(pools)==set(broad)==set(near)
    (output/"held-questions.csv").write_bytes(held_bytes)
    extra=[]
    for prefix,name in ADDITIONS:
        path=next(p for p in INPUT.rglob(name) if prefix in str(p))
        frame=read(path).loc[questions.index]
        assert set(frame.index)==set(questions.index)
        extra.append(frame)
    shadow=read(next(INPUT.rglob("shadow-trained.csv"))).loc[questions.index]
    corpus=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times=corpus.date.astype(str).to_dict()
    texts=corpus.text.to_dict()
    tasks={}
    for row in questions.itertuples():
        key=row.Index
        additions=[(frame.at[key,"answer"],[int(p) for p in frame.at[key,"evidence"].split()])
                   for frame in extra if frame.at[key,"answer"]!=shadow.at[key,"answer"]]
        choices=possibilities(row,pools[key],additions,broad[key],near[key],score)
        assert 1<=len(choices)<=6
        references=[p for block in zip_longest(*(option["evidence"][:2] for option in choices))
                    for p in block if p is not None]
        selected=list(dict.fromkeys([*references,*near[key][:1],*broad[key][:3]]))[:10]
        cutoff=date.fromisoformat(row.asked_at)
        assert all(date.fromisoformat(times[p])<=cutoff for option in choices for p in option["evidence"])
        assert all(date.fromisoformat(times[p])<=cutoff for p in selected)
        docs=[(p,times[p],excerpts(row.question,texts[p],row.answer_format)[:190]) for p in selected]
        tasks[key]=(row,choices,docs)
    path=output/"choices.json"
    path.write_text(json.dumps({key:choices for key,(_,choices,_) in tasks.items()},ensure_ascii=False,sort_keys=True)+"\n")
    digest=sha256(path.read_bytes()).hexdigest()

    server=model_server(cuda=cuda,teacher=teacher)
    direct,guarded=shadow.copy(),shadow.copy()
    try:
        ids={label:api("/tokenize",dict(content=label,add_special=False))["tokens"] for label in LABELS}
        assert all(len(value)==1 for value in ids.values())
        tokens={label:value[0] for label,value in ids.items()}
        with (output/"distributions.jsonl").open("w") as log:
            for i,(key,(row,choices,docs)) in enumerate(tasks.items()):
                a=score_order(row,choices,docs,tokens)
                b=score_order(row,choices[::-1],docs,tokens)[::-1]
                rank=[.5*(p+q) for p,q in zip(a,b)]
                best=max(range(len(rank)),key=rank.__getitem__)
                selected=choices[best]
                result=(selected["answer"]," ".join(map(str,selected["evidence"])))
                direct.loc[key]=result
                if rank[best]>=.72 and a[best]==max(a) and b[best]==max(b):
                    guarded.loc[key]=result
                log.write(json.dumps(dict(qid=key,forward=a,reverse=b))+"\n")
                log.flush()
                if (i+1)%10==0:
                    print("Compared options",i+1,"of",len(tasks),flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()

    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in questions.index}
    oracle=score.total([max((score.score_item(item,p) for p in tasks[key][1]),key=lambda row:row["s"])
                        for key,item in gold.items()])
    report=dict(choices_sha256=digest,available_options_ceiling=oracle,variants={})
    for name,pred in (("shadow",shadow),("direct",direct),("guarded",guarded)):
        outfile=output/f"{name}.csv"
        pred.to_csv(outfile)
        assert not submission.validate_rows(submission.read_csv(outfile,["qid","answer","evidence"],exact=True),
            submission.read_csv(output/"held-questions.csv",["qid","answer_format"]),set(texts))
        grades=[score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
                for key,item in gold.items()]
        report["variants"][name]=dict(S=score.total(grades),correct=sum(row["a"]>0 for row in grades),
                                       changed=int((pred!=shadow).any(axis=1).sum()),
                                       sha256=sha256(outfile.read_bytes()).hexdigest())
    (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    run(cuda="--cuda" in sys.argv,teacher="--teacher" in sys.argv)
