"""Compare a multiple-choice reader with and without cloze examples from the archive."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, __version__ as transformers_version

from train_proof_reader import MODEL, RELEASE, acquire, read, take


INPUT = Path("/kaggle/input")
SEED = 3152
ANSWERS = "abcd"
OPTION_LABEL = re.compile(r"^\s*[abcdабвг]\s*[:.)]\s*", re.I)
BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
WORD = re.compile(r"[а-яa-z0-9]{3,}")
QUOTE = re.compile(r"«([^«»\n]{4,48})»")
NUMBER = re.compile(r"(?<![\w.,])\d+(?:[ \xa0]\d{3})*(?:[.,]\d+)?(?![\w.,])")
MEASURE = re.compile(r"^\s*(?:руб|₽|%|процент|километр|метр|км\b|м²|кв\.|человек|людей|жител|посетител|участник|"
                     r"объект|штук|мест|тонн|тысяч|млн|миллион|млрд|миллиард)",re.I)


def load_rank(name):
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name==name)
    raw = path.read_bytes()
    expected = json.loads(path.with_name("metrics.json").read_bytes())["sha256"]
    digest = sha256(raw).hexdigest()
    assert digest==(expected["ranks"] if isinstance(expected,dict) else expected)
    return json.loads(raw),digest


def stems(text):
    stop={"котор","выбер","какой","какая","какие","укажи","назов","сколь","прави","ответ"}
    return {w[:5] for w in WORD.findall(text.lower().replace("ё","е"))}-stop


def excerpt(question,options,text,day):
    lines=[line.strip() for line in BREAK.split(text) if line.strip()][:45]
    query=stems(question)
    variants=[stems(value) for value in options]

    def strength(line):
        words=stems(line)
        ratio=max((len(words&v)/max(1,len(v)) for v in variants),default=0.)
        return (len(query&words)+.8*ratio)/(1+len(line)/280)

    order=sorted(range(len(lines)),key=lambda i:(-strength(lines[i]),i))[:3]
    return f"Публикация {day}. " + " ".join(lines[i][:135] for i in sorted(order))


def format_options(actual, other, rng):
    normalized=lambda value: " ".join(value.casefold().split())
    wrong=list({normalized(value):value for value in other if normalized(value)!=normalized(actual)}.values())
    if len(wrong)<3:
        return None
    if len(wrong)>3:
        wrong=list(rng.choice(wrong,size=3,replace=False))
    options=[actual,*wrong]
    order=rng.permutation(len(options))
    return [options[i] for i in order],int(np.flatnonzero(order==0)[0])


def synthetic_choice(text, siblings, rng):
    for line in BREAK.split(text):
        if not (48<=len(line)<=155 and len(stems(line))>=6):
            continue
        mentions=[m for m in NUMBER.finditer(line) if MEASURE.match(line[m.end():])]
        if mentions:
            hit=mentions[0]
            actual=hit[0]
            clean=re.sub(r"\s","",actual).replace(",",".")
            value=float(clean)
            if not (0<value<=1e9):
                continue
            numeric=[m[0] for m in mentions[1:] if float(re.sub(r"\s","",m[0]).replace(",","."))!=value]
            for gap in (.13,.27,.39,.61):
                for scale in (1-gap,1+gap):
                    x=value*scale
                    edited=str(int(round(x))) if value.is_integer() else format(x,".4g").replace(".",",")
                    if x>=0 and edited!=actual and edited.replace(",",".")!=clean:
                        numeric.append(edited)
            result=format_options(actual,numeric,rng)
            if result:
                options,label=result
                return "Какое число пропущено? "+line[:hit.start()]+"____"+line[hit.end():],options,label
        mentions=list(QUOTE.finditer(line))
        if mentions:
            hit=mentions[0]
            actual=hit[1]
            others=[m[1] for m in QUOTE.finditer(text)] + siblings
            similar=[v for v in others if abs(len(v.split())-len(actual.split()))<=2]
            result=format_options(actual,similar,rng)
            if result:
                options,label=result
                return "Какое название пропущено? "+line[:hit.start()]+"«____»"+line[hit.end():],options,label
    return None


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(MODEL,local_files_only=True,add_pooling_layer=False)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[0].requires_grad_(False)
        self.head=nn.Sequential(nn.Dropout(.10),nn.Linear(self.encoder.config.hidden_size,1))

    def forward(self,batch):
        return self.head(self.encoder(**batch).last_hidden_state[:,0]).flatten()


def fit(examples,encoded,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=Reader()
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=3e-5,weight_decay=.035)
    offsets=np.array([i for i,_,_ in examples],dtype=int)
    labels=np.array([y for _,y,_ in examples],dtype=np.int64)
    weights=np.array([w for _,_,w in examples],dtype=np.float32)
    for epoch in range(3):
        model.train()
        order=rng.permutation(len(examples))
        for start in range(0,len(order),16):
            idx=order[start:start+16]
            batch=(offsets[idx,None]+np.arange(4)[None,:]).ravel()
            target=torch.from_numpy(labels[idx])
            multiplier=torch.from_numpy(weights[idx])
            values=model(take(encoded,batch)).reshape(-1,4)
            yes=target>=0
            relative=F.cross_entropy(values,target,ignore_index=-1,reduction="none")
            stated=values.gather(1,target.clamp_min(0)[:,None]).squeeze(1)
            support=torch.where(yes,stated,values.max(1).values)
            cal=F.binary_cross_entropy_with_logits(support,yes.float(),reduction="none")
            loss=((relative+.37*cal)*multiplier).sum()/multiplier.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        print("NTO_CHOICE_WITNESS_EPOCH",seed,epoch+1,len(examples),flush=True)
    return model.eval()


def infer(model,keys,contexts,encoded):
    all_pairs=list(dict.fromkeys(i for k in keys for i,_ in contexts[k]))
    scores={}
    with torch.inference_mode():
        for start in range(0,len(all_pairs),32):
            selected=all_pairs[start:start+32]
            flat=(np.asarray(selected)[:,None]+np.arange(4)[None,:]).ravel()
            values=model(take(encoded,flat)).reshape(-1,4).numpy()
            scores.update(zip(selected,values,strict=True))
    output={}
    for k in keys:
        pairs=contexts[k]
        values=np.stack([scores[i] for i,_ in pairs])
        values-=.09*np.arange(len(pairs))[:,None]
        maxima=values.max(0)
        order=sorted(range(4),key=lambda j:(-maxima[j],j))
        result=[]
        for choice in order[:2]:
            idx=np.argsort(-values[:,choice],kind="stable")
            refs=[pairs[i][1] for i in idx[:5]]
            result.append(dict(answer=ANSWERS[choice],evidence=refs,support=float(maxima[choice])))
        output[k]=result
    return output


def run(output, max_synthetic):
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    from split_by_ids import reader_folds
    import score
    import submission

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    all_questions=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates={p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    raw,raw_sha=load_rank("contrastive-retrieval")
    adapted,adapted_sha=load_rank("trained-background-merge")
    rng=np.random.default_rng(SEED)
    owners=defaultdict(set)
    rows=[]
    official=defaultdict(list)
    synthetic=defaultdict(list)
    contexts={}

    def pack(question,options,document):
        start=len(rows)
        rows.extend((question[:210]+" Ответ: "+answer[:105],document) for answer in options)
        return start

    for k,g in gold.items():
        for p in g["_G"]:
            owners[p].add(groups[k])
    for row in all_questions.itertuples():
        if row.answer_format!="choice":
            continue
        k=row.Index
        limit=date.fromisoformat(row.asked_at)
        options=[OPTION_LABEL.sub("",str(value)).strip() for value in json.loads(row.options)]
        assert len(options)==4
        evidence=gold[k]["_G"] if k in gold else []
        hits=adapted[k]["background"][:8]
        negatives=[p for p in raw[k]["dense"][:14] if p not in evidence][:2] if k in gold else []
        cache={}
        for p in dict.fromkeys([*hits,*evidence,*negatives]):
            assert dates[p]<=limit
            text=excerpt(row.question,options,posts.at[p,"text"],dates[p])
            cache[p]=pack(row.question,options,text)
        contexts[k]=[(cache[p],p) for p in hits]
        if k not in gold:
            continue
        answer=ANSWERS.index(gold[k]["answer"])
        official[k].extend((cache[p],answer,1.) for p in evidence[:3])
        official[k].extend((cache[p],-1,.48) for p in negatives)

    siblings=defaultdict(list)
    for p,owner in owners.items():
        if len(owner)==1:
            siblings[next(iter(owner))].extend(m[1] for m in QUOTE.finditer(posts.at[p,"text"]))
    for p,owner in sorted(owners.items()):
        if len(owner)!=1:
            continue
        group=next(iter(owner))
        doc=posts.at[p,"text"]
        candidate=synthetic_choice(doc,siblings[group],rng)
        if candidate:
            question,options,label=candidate
            text=excerpt(question,options,doc,dates[p])
            if options[label].casefold() in text.casefold():
                synthetic[group].append((pack(question,options,text),label,.56))

    acquire()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    x,y=zip(*rows,strict=True)
    encoded=tokenizer(list(x),list(y),padding="max_length",truncation=True,max_length=172,return_tensors="pt")
    print("NTO_CHOICE_WITNESS_READY",len(contexts),sum(map(len,official.values())),sum(map(len,synthetic.values())),flush=True)

    arms={f"{model}_{policy}":origin.copy() for model in ("real","synth") for policy in ("direct","guarded")}
    scores={}
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(all_questions))))
    for fold,(fit_ids,held_ids) in enumerate(folds):
        keep=set(groups.iloc[fit_ids])
        seen=set(groups.reindex(all_questions.index[held_ids]).dropna())
        assert not keep&seen
        gold_train=[example for k in train.index[fit_ids] for example in official[k]]
        weak=[example for k in sorted(keep) for example in synthetic[k]]
        if max_synthetic and len(weak)>max_synthetic:
            selected=np.random.default_rng(SEED+fold).choice(len(weak),size=max_synthetic,replace=False)
            weak=[weak[i] for i in sorted(selected)]
        keys=all_questions.index[held_ids].intersection(contexts)
        for name,examples in (("real",gold_train),("synth",[*gold_train,*weak])):
            model=fit(examples,encoded,SEED+fold)
            for k,options in infer(model,keys,contexts,encoded).items():
                top,runner=options
                values=top["answer"]," ".join(map(str,top["evidence"]))
                arms[f"{name}_direct"].loc[k]=values
                if top["support"]>=.6 and top["support"]-runner["support"]>=1.20:
                    arms[f"{name}_guarded"].loc[k]=values
                scores.setdefault(k,{})[name]=options if runner["support"]>=.50 and top["support"]-runner["support"]<=.45 else [top]
        print("NTO_CHOICE_WITNESS_FOLD",fold,len(keys),len(gold_train),len(weak),flush=True)

    def measure(frame):
        return {k:score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,g in gold.items()}
    base=measure(origin)
    readers={name:measure(frame) for name,frame in arms.items()}
    scope=train.index.intersection(contexts)
    report=dict(baseline=score.total(base.values()),choice_baseline=score.total([base[k] for k in scope]),
                arms={},raw_sha256=raw_sha,retrieval_sha256=adapted_sha,seed=SEED,release=RELEASE,
                max_synthetic=max_synthetic,option_labels_stripped=True,
                versions={"torch":torch.__version__,"transformers":transformers_version,"numpy":np.__version__})
    for name,frame in arms.items():
        files={}
        for part,questions in (("train",train),("test",test)):
            path=output/f"{name}-{part}.csv"
            saved=frame.loc[questions.index]
            saved.to_csv(path)
            assert all(dates[int(pid)]<=date.fromisoformat(questions.at[k,"asked_at"]) for k,r in saved.evidence.items() for pid in r.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert saved.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(saved.ne(origin.loc[saved.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after=readers[name]
        comparison=readers[name.replace("synth","real")] if name.startswith("synth") else base
        cluster=defaultdict(lambda:np.zeros(3))
        for k,r in base.items():
            cluster[groups[k]]+=r["w"]*np.array([after[k]["s"]-r["s"],after[k]["s"]-comparison[k]["s"],1.])
        b=np.array(list(cluster.values()))
        sample=b[np.random.default_rng(SEED).integers(len(b),size=(1200,len(b)))].sum(1)
        ci=np.quantile(100*sample[:,:2]/sample[:,2:3],[.025,.975],axis=0).T.tolist()
        report["arms"][name]=dict(S=score.total(after.values()),choice=score.total([after[k] for k in scope]),files=files,
                                  CI=ci[0],effect=ci[1])
    artifact=json.dumps(scores,sort_keys=True).encode()
    (output/"predictions.json").write_bytes(artifact)
    report["predictions_sha256"]=sha256(artifact).hexdigest()
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CHOICE_WITNESS_RESULT",{name:v["S"] for name,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/choice-witnesses-clean"))
    parser.add_argument("--max-synthetic", type=int, default=288, help="Use 0 for all examples.")
    args=parser.parse_args([] if "ipykernel" in sys.modules else None)
    if args.max_synthetic<0:
        parser.error("--max-synthetic must be nonnegative")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with threadpool_limits(4):
        run(args.output,args.max_synthetic)
