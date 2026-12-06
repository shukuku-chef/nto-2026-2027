"""Re-rank a wide source pool for a fixed number of reader slots."""

from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from isolated_reader_vote import FILES, INPUT, read
from isolated_temporal_retrieval import lexical_scores, top_n, words


OUT = Path("/kaggle/working/isolated-context-packer")
BUDGETS = (5,8,16,24,32,64)


def padded_ranking_loss(model,examples,cover_all):
    features,positive,weights=zip(*examples)
    padding=nn.utils.rnn.pad_sequence
    inputs=padding(features,batch_first=True)
    labels=padding(positive,batch_first=True)
    lengths=torch.tensor([len(row) for row in features])
    real=torch.arange(inputs.size(1))[None,:]<lengths[:,None]
    logits=model(inputs).squeeze(-1)
    count=labels.sum(1)
    if cover_all:
        numerator=logits.masked_fill(~labels,0).sum(1)/count
    else:
        numerator=torch.logsumexp(logits.masked_fill(~labels,-torch.inf),dim=1)-count.log()
    normalizer=torch.logsumexp(logits.masked_fill(~real,-torch.inf),dim=1)
    return ((normalizer-numerator)*torch.as_tensor(weights,dtype=logits.dtype)).mean()


def fit_ranker(bank,gold,attachment,use_interaction, *, cover_all=False, batch_documents=False):
    examples=[]
    for key in gold:
        if key not in bank:
            continue
        pids,x=bank[key]
        mask=np.isin(pids,gold[key]["_G"])
        if mask.any():
            inp=np.column_stack((x,attachment[key])) if use_interaction else x
            examples.append((torch.from_numpy(inp),torch.from_numpy(mask),np.sqrt(gold[key]["_w"])))
    assert examples
    torch.manual_seed(42)
    state=np.random.default_rng(42)
    model=nn.Sequential(nn.Linear(examples[0][0].shape[1],40),nn.Tanh(),nn.Dropout(.10),nn.Linear(40,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.08)
    for _ in range(14):
        order=state.permutation(len(examples))
        for start in range(0,len(order),16):
            batch=[examples[idx] for idx in order[start:start+16]]
            opt.zero_grad(set_to_none=True)
            if batch_documents:
                loss=padded_ranking_loss(model,batch,cover_all)
            else:
                parts=[]
                for x,mask,weight in batch:
                    logits=model(x).flatten()
                    positives=logits[mask]
                    numerator=positives.mean() if cover_all else torch.logsumexp(positives,dim=0)-np.log(int(mask.sum()))
                    parts.append((torch.logsumexp(logits,dim=0)-numerator)*weight)
                loss=torch.stack(parts).mean()
            loss.backward()
            opt.step()
    return model.eval()


def rank_questions(model, bank, attachment, keys, use_interaction):
    with torch.inference_mode():
        for key in keys:
            ids,x=bank[key]
            values=np.column_stack((x,attachment[key])) if use_interaction else x
            weight=model(torch.from_numpy(values)).flatten().numpy()
            order=np.lexsort((ids,-weight))
            yield key,ids[order].astype(int).tolist()


def run(include_fit_contexts=False):
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score
    import submission

    broad_path=next(INPUT.rglob("rankings.json"))
    broad=json.loads(broad_path.read_text())
    near=json.loads(next(INPUT.rglob("neighbors.json")).read_text())["several-anchors"]
    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        fit_bytes,held_bytes=[bundle.read("reference/2b/data/"+n) for n in ("train.csv","test.csv")]
        train,held=[read(io.BytesIO(raw)) for raw in (fit_bytes,held_bytes)]
        readers={part:[read(io.BytesIO(bundle.read(name.removesuffix(".csv")+part+".csv")))
                       for name,_ in FILES] for part in ("-oof","")}
    groups=read(data/"train_groups.csv")["group"]
    assert len(train)==600 and len(held)==200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert set(broad["temporal"])==set(near)==set(held.index)
    (OUT/"held-questions.csv").write_bytes(held_bytes)
    with TemporaryDirectory() as temp:
        path=Path(temp)/"train.csv"
        path.write_bytes(fit_bytes)
        fit={r["id"]:r for r in score.load_gold([str(path)])}
    question_ids=pd.read_csv(data/"train.csv",usecols=["qid"],dtype=str).qid
    index={key:i for i,key in enumerate(question_ids)}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    post_ids=posts.index.to_numpy()
    locate={p:i for i,p in enumerate(post_ids)}
    dates=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    text=posts.text.to_dict()
    vectors=np.load(next(INPUT.rglob("archive-vectors.npy")),mmap_mode="r")
    assert len(vectors)==len(question_ids)+len(posts)
    passages=vectors[len(question_ids):]
    public=pd.concat([train[held.columns],held])
    lexical, query=lexical_scores(posts.text.to_numpy(),public.question)
    shadow=read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    anchor_model=next(i for i,(name,_) in enumerate(FILES) if name.endswith("/grounded-support.csv"))
    origin=pd.concat([readers["-oof"][anchor_model],shadow])
    bank,attachment={},{}
    torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        for start in range(0,len(public),16):
            batch=public.iloc[start:start+16]
            cos=vectors[[index[key] for key in batch.index]]@passages.T
            for offset,(key,row) in enumerate(batch.iterrows()):
                cutoff=np.datetime64(row.asked_at)
                past=dates<=cutoff
                dense=cos[offset]
                dense[~past]=-np.inf
                bm25=np.asarray(lexical[:,query[start+offset].indices].sum(axis=1)).ravel()
                bm25/=max(1.,bm25.max())
                bm25[~past]=-np.inf
                subset=readers["-oof" if key in fit else ""]
                votes=Counter(pid for reader in subset for pid in map(int,reader.at[key,"evidence"].split()))
                old=list(map(int,origin.at[key,"evidence"].split()))
                e5=[int(post_ids[i]) for i in top_n(dense,64) if past[i]]
                lex=[int(post_ids[i]) for i in top_n(bm25,48) if past[i]]
                if key in fit:
                    neighbors=[]
                    if old:
                        anchor=.52*dense+.48*(passages[locate[old[0]]]@passages.T)
                        neighbors=[int(post_ids[i]) for i in top_n(anchor,24) if past[i]]
                    ordering=[*e5,*lex,*neighbors]
                else:
                    ordering=[*broad["temporal"][key],*broad["e5"][key],*broad["lexical"][key],*near[key]]
                    neighbors=near[key]
                ids=list(dict.fromkeys([*old,*votes,*ordering]))
                ids=[p for p in ids if past[locate[p]]]
                row_features=[]
                subject=words(row.question)
                old_order={p:j+1 for j,p in enumerate(old)}
                near_set=set(neighbors)
                for p in ids:
                    j=locate[p]
                    body=words(text[p][:1600])
                    lag=int((cutoff-dates[j]).astype(int))
                    row_features.append([dense[j],bm25[j],len(subject&body)/max(1,len(subject)),
                                         np.log1p(votes[p]),1/old_order[p] if p in old_order else 0,
                                         np.log1p(lag)/8,p in near_set,*(row.answer_format==f for f in
                                         ("number","date","choice","status","yesno"))])
                bank[key]=(np.asarray(ids),np.asarray(row_features,dtype=np.float32))
                attachment[key]=8*passages[[locate[p] for p in ids]]*vectors[index[key]]
    print("Source examples built",len(bank),flush=True)

    rankings={}
    for name,use_interaction in (("features",False),("interaction",True)):
        model=fit_ranker(bank,fit,attachment,use_interaction)
        rankings[name]=dict(rank_questions(model,bank,attachment,held.index,use_interaction))
    if include_fit_contexts:
        fit_ranks={}
        fit_groups=groups.loc[train.index]
        for learn,read_only in GroupKFold(3).split(train,groups=fit_groups):
            assert set(fit_groups.iloc[learn]).isdisjoint(fit_groups.iloc[read_only])
            model=fit_ranker(bank,{key:fit[key] for key in train.index[learn]},attachment,True)
            fit_ranks.update(rank_questions(model,bank,attachment,train.index[read_only],True))
        assert set(fit_ranks)==set(train.index)
        (OUT/"train-context-ranks.json").write_text(json.dumps(fit_ranks,sort_keys=True)+"\n")
    rank_file=OUT/"context-ranks.json"
    rank_file.write_text(json.dumps(rankings,sort_keys=True)+"\n")
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in held.index}
    metrics=dict(rankings_sha256=sha256(rank_file.read_bytes()).hexdigest(),variants={})
    for name,order in rankings.items():
        result={}
        pred=shadow.copy()
        for key in pred.index:
            if pred.at[key,"answer"] not in {"skip","no_info"}:
                pred.at[key,"evidence"]=" ".join(map(str,order[key][:5]))
        for budget in BUDGETS:
            result[f"ceiling_{budget}"]=score.total([score.score_item(g,dict(answer=g["answer"],
                evidence=[p for p in g["_G"] if p in set(order[key][:budget])][:5])) for key,g in gold.items()])
        result["fixed_answers_S"]=score.total([score.score_item(g,dict(answer=pred.at[key,"answer"],
            evidence=pred.at[key,"evidence"].split())) for key,g in gold.items()])
        path=OUT/f"{name}.csv"
        pred.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(OUT/"held-questions.csv",["qid","answer_format"]),set(posts.index))
        assert all(dates[locate[p]]<=np.datetime64(held.at[key,"asked_at"]) for key,ids in order.items() for p in ids)
        metrics["variants"][name]=result
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    run(include_fit_contexts="--fit-contexts" in sys.argv)
