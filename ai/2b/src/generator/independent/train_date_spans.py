"""Train a date reader on verified examples and exact dates removed from news sentences."""

from collections import defaultdict
from datetime import date
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, __version__ as transformers_version

from train_proof_reader import MODEL, RELEASE, acquire, read, take


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/date-span-training")
SEED = 3959
LIMIT = 176
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
WORDS = re.compile(r"[а-яa-z]{3,}")
ISO = re.compile(r"(?<!\d)20\d\d-[01]\d-[0-3]\d(?!\d)")
TOKEN_DATE = re.compile(r"\d{1,2}|сегодня|вчера|завтра|послезавтра|позавчера",re.I)
EVENT = re.compile(r"состоял|прош[её]л|откр[оы]|запус|заверш|заработ|назнач|намеч|ожида|должн|нач[аен]|пройдет|введ",re.I)
PLAN = re.compile(r"намеч|ожида|должн|назнач|план|состоит|откроет|пройдет|стартует|начн",re.I)
NEGATIVE = re.compile(r"отмен|не\s+(?:состоит|откро|пройд|будет)|перенес|отлож",re.I)


def stems(text):
    return {word[:5] for word in WORDS.findall(text.lower().replace("ё","е")) if word!="когда"}


def evidence(question,text,day):
    query = stems(question)
    sentences = [s.strip() for s in SENTENCES.split(text) if s.strip()][:40]
    if not sentences:
        return f"Дата публикации {day}."
    rank = sorted(range(len(sentences)),key=lambda i:(-len(stems(sentences[i])&query)/(1+len(sentences[i])/260),i))
    included = sorted(set([0,*rank[:3]]))
    return f"Дата публикации {day}. " + " ".join(sentences[i][:140] for i in included)


def candidates(text,published,asked,parse,calendar):
    normalized = text.lower().replace("ё","е")
    explicit = {m.start():m.end() for m in calendar.finditer(normalized)}
    output = []
    for day,start,kind in parse(normalized,published):
        if kind not in (1,2,3):
            continue
        end = explicit.get(start)
        if end is None:
            match = TOKEN_DATE.match(normalized,start)
            if not match:
                continue
            end = match.end()
        output.append((day,start,end))
    for m in ISO.finditer(normalized):
        try:
            day = date.fromisoformat(m[0])
        except ValueError:
            continue
        output.append((day,m.start(),m.end()))
    return [row for row in dict.fromkeys(output) if row[0]<=asked or
            (row[0]-asked).days<=366 and PLAN.search(normalized[max(0,row[1]-80):row[2]+70])
            and not NEGATIVE.search(normalized[max(0,row[1]-80):row[2]+70])]


def make_synthetic(text,published,parse,calendar):
    for line in SENTENCES.split(text):
        if not (43<=len(line)<=160 and EVENT.search(line) and not NEGATIVE.search(line)):
            continue
        dates = candidates(line,published,published,parse,calendar)
        if len(dates)!=1:
            continue
        day,start,end = dates[0]
        if not (calendar.match(line.lower().replace("ё","е"),start) or ISO.match(line,start)):
            continue
        clause = (line[:start]+" "+line[end:]).strip(" .?!,:—–-")
        clause = re.sub(r"\b(?:в|на|до|к)\s+(?=[,.;]|$)","",clause).strip()
        if len(stems(clause))<4:
            continue
        header=f"Дата публикации {published}. "
        query=f"Когда {clause[:1].lower()}{clause[1:]}?"
        return query,header+line,(day,start+len(header),end+len(header))
    return None


def batch_encode(rows,tokenizer):
    encoded = tokenizer([r[0] for r in rows],[r[1] for r in rows],max_length=LIMIT,truncation=True,
                        padding="max_length",return_offsets_mapping=True,return_tensors="pt")
    offsets = encoded.pop("offset_mapping").numpy()
    mapped = []
    for i,(_,_,dates) in enumerate(rows):
        sequence = np.array([s==1 for s in encoded.sequence_ids(i)])
        starts,ends = offsets[i].T
        result = []
        for day,left,right in dates:
            first = np.flatnonzero(sequence & (starts<=left) & (ends>left))
            last = np.flatnonzero(sequence & (starts<right) & (ends>=right))
            if len(first)==1 and len(last)==1 and first[0]<=last[0]:
                result.append((day,int(first[0]),int(last[0])))
        mapped.append(result)
    return encoded,mapped


def fit(rows,encoded,mapped,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=AutoModelForQuestionAnswering.from_pretrained(MODEL,local_files_only=True)
    model.base_model.embeddings.requires_grad_(False)
    model.base_model.encoder.layer[0].requires_grad_(False)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-5,weight_decay=.025)
    samples=[]
    for i,target,weight in rows:
        if target is None:
            samples.append((i,0,0,weight))
        else:
            match=next(((s,e) for d,s,e in mapped[i] if d==target),None)
            if match:
                samples.append((i,*match,weight))
    ix,start,end,weights=map(np.asarray,zip(*samples,strict=True))
    for ep in range(2):
        model.train()
        order=rng.permutation(len(ix))
        for offset in range(0,len(order),24):
            b=order[offset:offset+24]
            output=model(**take(encoded,ix[b]))
            loss=F.cross_entropy(output.start_logits,torch.from_numpy(start[b]),reduction="none")
            loss+=F.cross_entropy(output.end_logits,torch.from_numpy(end[b]),reduction="none")
            multiplier=torch.tensor(weights[b],dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            ((loss*multiplier).sum()/multiplier.sum()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        print("NTO_DATE_SPAN_EPOCH",seed,ep+1,len(samples),flush=True)
    return model.eval()


def predict(model,keys,contexts,encoded,mapped,prior):
    positions=list(dict.fromkeys(i for k in keys for i,_ in contexts[k]))
    scores={}
    with torch.inference_mode():
        for start in range(0,len(positions),48):
            part=positions[start:start+48]
            result=model(**take(encoded,part))
            for i,left,right in zip(part,result.start_logits.numpy(),result.end_logits.numpy(),strict=True):
                scores[i]=[(d,float(left[a]+right[b]-left[0]-right[0])) for d,a,b in mapped[i]]
    outputs={}
    for k in keys:
        options=defaultdict(list)
        for rank,(i,p) in enumerate(contexts[k]):
            for when,strength in scores[i]:
                options[when].append((strength-.10*rank,p))
        ranked=sorted(((max(vals)[0],d) for d,vals in options.items()),reverse=True)
        if not ranked:
            continue
        top,day=ranked[0]
        second=ranked[1][0] if len(ranked)>1 else -20.
        refs=list(dict.fromkeys([*(p for _,p in sorted(options[day],reverse=True)),*prior[k]["evidence"]]))[:5]
        outputs[k]=dict(answer=str(day),evidence=refs),top,top-second
    return outputs


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    for name in ("quantities.py","split_by_ids.py"):
        sys.path.insert(0,str(next(INPUT.rglob(name)).parent))
    sys.path.insert(0,str(data))
    from quantities import dates as parse_dates,calendar
    from split_by_ids import reader_folds
    import score
    import submission

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")])}
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    prior={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in origin.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates={p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="trained-background-merge")
    rank_data=rank_file.read_bytes()
    checksum=sha256(rank_data).hexdigest()
    assert checksum==json.loads(rank_file.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
    ranks=json.loads(rank_data)
    acquire()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)

    rows=[]
    real=defaultdict(list)
    synthetic=defaultdict(list)
    owners=defaultdict(set)
    contexts={}
    for k,item in gold.items():
        for p in item["_G"]:
            owners[p].add(groups[k])
    for row in q.itertuples():
        if row.answer_format!="date":
            continue
        k=row.Index
        asked=date.fromisoformat(row.asked_at)
        retrieved=ranks[k]["background"][:12]
        docs=gold[k]["_G"] if k in gold else []
        answer=gold[k]["answer"] if k in gold else "no_info"
        actual=None if answer in score.SPECIAL else date.fromisoformat(answer)
        assert all(dates[p]<=asked for p in set(retrieved)|set(docs))
        ix={}
        for p in dict.fromkeys([*retrieved,*docs]):
            context=evidence(row.question,posts.at[p,"text"],dates[p])
            offered=candidates(context,dates[p],asked,parse_dates,calendar)
            ix[p]=len(rows)
            rows.append((row.question[:270],context,offered))
        contexts[k]=[(ix[p],p) for p in retrieved]
        if k not in gold:
            continue
        for p in docs[:3]:
            if actual is not None and any(d==actual for d,_,_ in rows[ix[p]][2]):
                real[k].append((ix[p],actual,1.))
        negatives=[p for p in retrieved if p not in docs and all(d!=actual for d,_,_ in rows[ix[p]][2])][:2]
        real[k].extend((ix[p],None,.42) for p in negatives)
    for p,owners_set in sorted(owners.items()):
        if len(owners_set)!=1:
            continue
        item=make_synthetic(posts.at[p,"text"],dates[p],parse_dates,calendar)
        if item:
            question,context,span=item
            synthetic[next(iter(owners_set))].append((len(rows),span[0],.46))
            rows.append((question,context,[span]))
    encoded,mapped=batch_encode(rows,tokenizer)
    print("NTO_DATE_SPAN_READY",len(contexts),sum(map(len,real.values())),sum(map(len,synthetic.values())),flush=True)
    outputs={f"{model}_{policy}":origin.copy() for model in ("real","synth") for policy in ("direct","guarded")}
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    offered={}
    for fold,(fit_ids,predict_ids) in enumerate(folds):
        keep=set(groups.iloc[fit_ids])
        held=set(groups.reindex(q.index[predict_ids]).dropna())
        assert not keep&held
        train_rows=[v for k in train.index[fit_ids] for v in real.get(k,[])]
        weak=[v for group in sorted(keep) for v in synthetic[group]]
        keys=q.index[predict_ids].intersection(contexts)
        for mode,examples in (("real",train_rows),("synth",[*train_rows,*weak])):
            model=fit(examples,encoded,mapped,SEED+fold)
            for k,(guess,confidence,margin) in predict(model,keys,contexts,encoded,mapped,prior).items():
                answer=guess["answer"]," ".join(map(str,guess["evidence"]))
                outputs[f"{mode}_direct"].loc[k]=answer
                if confidence>=4 and margin>=2:
                    outputs[f"{mode}_guarded"].loc[k]=answer
                offered.setdefault(k,{})[mode]=dict(prediction=guess,confidence=confidence,margin=margin)
        print("NTO_DATE_SPAN_FOLD",fold,len(keys),len(train_rows),len(weak),flush=True)

    def evaluate(frame):
        return {k:score.score_item(item,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,item in gold.items()}
    old=evaluate(origin)
    date_ids=set(contexts)&set(gold)
    report=dict(baseline=score.total(old.values()),date_baseline=score.total([old[k] for k in date_ids]),
                seed=SEED,release=RELEASE,retrieval_sha256=checksum,arms={},
                versions={"torch":torch.__version__,"transformers":transformers_version,
                          "numpy":np.__version__,"pandas":pd.__version__})
    readers={}
    for mode,frame in outputs.items():
        files={}
        for part,questions in (("train",train),("test",test)):
            p=OUT/f"{mode}-{part}.csv"
            saved=frame.loc[questions.index]
            saved.to_csv(p)
            assert all(dates[int(pid)]<=date.fromisoformat(questions.at[k,"asked_at"]) for k,r in saved.evidence.items() for pid in r.split())
            assert not submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert saved.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(saved.ne(origin.loc[saved.index]).any(axis=1).sum()),sha256=sha256(p.read_bytes()).hexdigest())
        result=evaluate(frame)
        readers[mode]=result
        weights=defaultdict(lambda:np.zeros(2))
        for k,r in old.items():
            weights[groups[k]]+=r["w"]*np.array([result[k]["s"]-r["s"],1.])
        b=np.array(list(weights.values()))
        sample=b[np.random.default_rng(SEED).integers(len(b),size=(1200,len(b)))].sum(1)
        report["arms"][mode]=dict(S=score.total(result.values()),date_score=score.total([result[k] for k in date_ids]),
                                  files=files,CI=np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).tolist())
    report["paired_effect"]={}
    for policy in ("direct","guarded"):
        control=readers[f"real_{policy}"]
        version=readers[f"synth_{policy}"]
        by=defaultdict(lambda:np.zeros(2))
        for k,r in control.items():
            by[groups[k]]+=r["w"]*np.array([version[k]["s"]-r["s"],1.])
        rows_by_group=np.array(list(by.values()))
        sample=rows_by_group[np.random.default_rng(SEED).integers(len(rows_by_group),size=(1200,len(rows_by_group)))].sum(1)
        report["paired_effect"][policy]=dict(S=score.total(version.values())-score.total(control.values()),
            CI=np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).tolist())
    blob=json.dumps(offered,sort_keys=True).encode()
    (OUT/"predictions.json").write_bytes(blob)
    report["predictions_sha256"]=sha256(blob).hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_DATE_SPAN_RESULT",{name:v["S"] for name,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with threadpool_limits(4):
        run()
