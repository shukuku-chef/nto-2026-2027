"""Learn whether a dated publication supports the subject of an archive question."""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, __version__ as transformers_version


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/proof-reader")
MODEL = Path("/kaggle/temp/proof-reader-tiny")
RELEASE = "c229cb3125e1730ecaec1fd519b1375eeff9def1"
REPO = "Mathnub/rubert-tiny-sberquad-6ep-1"
HASHES = {
    "config.json":"ccfc056535dfc80fc6836237b8b3911845f2e6f92e2c6c822133d103828e3899",
    "pytorch_model.bin":"a3766124e894f6567177aa7b6f04223ffc526faa7108e5ebc81a8ea3b9dcade3",
    "special_tokens_map.json":"b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json":"8cfb8e4c8ec6c188c5c25d1ab34eeef6a502c2d871d531bd618dae7d230ea16f",
    "tokenizer_config.json":"e6f3b96db926a37d4039995fbf5ad17de158dfb8f6343d607e4dbaad18d75f5a",
    "vocab.txt":"f23c30b6a1f1b21926ef659a07c1bfaddd2fce80fbfd388226c5c10a0b8d80be",
}
SEED = 4182
STATES = ("promised","done","postponed","cancelled")
PATTERNS = tuple(re.compile(desc) for desc in (
    r"планиру|намеч|ожида|назнач|должн|состоится|откроет|пройдет",
    r"(?<!не )\b(?:прошел|прошла|открыли|состоял\w*|запустили|завершили|ввели\s+в\s+эксплуатацию)",
    r"перенос(?:ят|ится)?|перенес|отлож|сдвин",
    r"отмен|не\s+состоится|не\s+пройдет|не\s+будет\s+проводиться",
))
WORD = re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года время после перед ответ верно архив архиве публикация публикации новость новости сообщении известно состояние статус".split())
RULES = [(mode,margin,p) for mode in ("insert_evidence","status_evidence","status_answer")
         for margin in (.08,.15,.23,.33) for p in (.45,.60)]


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def unique(values):
    return list(dict.fromkeys(values))


def tokens(text):
    return {w[:5] for w in WORD.findall(text.lower().replace("ё","е")) if w not in STOP}


def acquire():
    MODEL.mkdir(parents=True,exist_ok=True)
    for name,digest in HASHES.items():
        path=MODEL/name
        if not path.exists():
            tmp=path.with_suffix(path.suffix+".part")
            subprocess.run(["curl","--http1.1","-fsSL","--retry","3","--connect-timeout","20",
                            "--max-time","240","-o",str(tmp),f"https://huggingface.co/{REPO}/resolve/{RELEASE}/{name}"],check=True)
            tmp.replace(path)
        with path.open("rb") as f:
            assert file_digest(f,"sha256").hexdigest()==digest,name


def excerpt(question,text,status):
    topic=tokens(question)
    sentences=[s for s in SENTENCES.split(text) if s.strip()] or [""]
    ranks=[]
    for i,line in enumerate(sentences):
        body=line.lower().replace("ё","е")
        hit=tokens(body)&topic
        cue=any(p.search(body) for p in PATTERNS) if status else False
        ranks.append((len(hit)/(1+len(line)/280)+.65*cue,i))
    best=[i for _,i in sorted(ranks,key=lambda x:(-x[0],x[1]))[:2]]
    ordered=sorted(set(best+[0]))
    body=" ".join(sentences[i][:160] for i in ordered)[:440]
    return body


class ProofReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(MODEL,local_files_only=True,add_pooling_layer=False)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[0].requires_grad_(False)
        self.dropout=nn.Dropout(.10)
        self.proof=nn.Linear(self.encoder.config.hidden_size,1)
        self.state=nn.Linear(self.encoder.config.hidden_size,len(STATES))

    def forward(self,batch):
        x=self.dropout(self.encoder(**batch).last_hidden_state[:,0])
        return self.proof(x).squeeze(-1),self.state(x)


def take(encoded,indices):
    source={key:values[indices] for key,values in encoded.items()}
    width=int(source["attention_mask"].sum(1).max())
    return {key:values[:,:width] for key,values in source.items()}


def train_model(fit,packets,encoded,annotated,classes,weights,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=ProofReader()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=3e-5,weight_decay=.025)
    sampled=[(k,[i for i in packets[k]["training"] if annotated[i]],
                [i for i in packets[k]["training"] if not annotated[i]]) for k in fit]
    sampled=[row for row in sampled if row[1] and row[2]]
    for epoch in range(2):
        rows=[]
        for k,pos,neg in sampled:
            p=list(rng.choice(pos,min(len(pos),3),replace=False))
            hard=neg[:4]
            remaining=[i for i in neg if i not in hard]
            n=[*hard,*rng.choice(remaining,min(len(remaining),2),replace=False)]
            rows.extend((v,weights[k]/len(p)) for v in p)
            rows.extend((v,weights[k]/len(n)) for v in n)
        indices=np.asarray([item[0] for item in rows],dtype=int)
        sample_weights=np.asarray([item[1] for item in rows],dtype=np.float32)
        model.train()
        losses=[]
        order=rng.permutation(len(indices))
        for start in range(0,len(order),30):
            part=order[start:start+30]
            ix=indices[part]
            logits,states=model(take(encoded,ix))
            target=torch.from_numpy(annotated[ix])
            sample=torch.from_numpy(sample_weights[part])
            loss=(F.binary_cross_entropy_with_logits(logits,target,reduction="none")*sample).mean()
            y=torch.from_numpy(classes[ix])
            usable=y>=0
            if bool(usable.any()):
                loss=loss+.38*F.cross_entropy(states[usable],y[usable])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        print("NTO_PROOF_EPOCH",seed,epoch+1,len(rows),round(float(np.mean(losses)),5),flush=True)
    return model.eval()


def predict(model,keys,packets,encoded,current,document_scores=None):
    order=unique(i for k in keys for i in packets[k]["inference"])
    result={}
    with torch.inference_mode():
        for start in range(0,len(order),64):
            ix=order[start:start+64]
            proof,state=model(take(encoded,ix))
            result.update(zip(ix,zip(proof.sigmoid().tolist(),state.softmax(-1).tolist()),strict=True))
    proposals={}
    for k in keys:
        pack=packets[k]
        ids=pack["ids"]
        rows=[result[i] for i in pack["inference"]]
        proof=np.array([p for p,_ in rows])
        state=np.array([v for _,v in rows])
        if document_scores is not None:
            document_scores[k]=[[int(p),round(float(s),6)] for p,s in zip(ids,proof,strict=True)]
        prior=current[k]
        old=prior["answer"]
        by_id=dict(zip(ids,proof,strict=True))
        order=np.argsort(-proof,kind="stable")
        fill=unique([ids[i] for i in order]+prior["evidence"])[:5]
        response={}
        if old not in ("skip","no_info"):
            response["all_evidence"]=(dict(answer=old,evidence=fill),0.,float(proof.max()))
            extra=next((ids[i] for i in order if ids[i] not in prior["evidence"]),None)
            if extra is not None:
                previous=max((by_id.get(p,0.) for p in prior["evidence"]),default=0.)
                refs=unique([extra,*prior["evidence"]])[:5]
                response["insert_evidence"]=(dict(answer=old,evidence=refs),float(by_id[extra]-previous),float(by_id[extra]))
        if not pack["status"]:
            proposals[k]=response
            continue
        masks=np.asarray(pack["cue"])
        joint=state*proof[:,None]*np.where(masks,1.,.28)
        top=joint.max(0)
        best_state=int(np.argmax(top))
        i=int(np.argmax(joint[:,best_state]))
        if old in STATES:
            current_state=STATES.index(old)
            same=int(np.argmax(joint[:,current_state]))
            if masks[same,current_state]:
                source=ids[same]
                previous=max((by_id.get(p,0.) for p in prior["evidence"]),default=0.)
                refs=unique([source,*prior["evidence"]])[:5]
                response["status_evidence"]=(dict(answer=old,evidence=refs),float(proof[same]-previous),float(proof[same]))
            if best_state!=current_state and masks[i,best_state]:
                refs=unique([ids[i],*prior["evidence"]])[:5]
                response["status_answer"]=(dict(answer=STATES[best_state],evidence=refs),float(top[best_state]-top[current_state]),float(proof[i]))
        proposals[k]=response
    return proposals


def pick(proposals,rule):
    mode,margin,confidence=rule
    candidate=proposals.get(mode)
    if candidate and candidate[1]>=margin and candidate[2]>=confidence:
        return candidate[0]


def select_rule(proposals,cal,groups,gold,old,score):
    gains=defaultdict(Counter)
    for k in cal:
        for rule in RULES:
            row=pick(proposals[k],rule)
            if row:
                difference=score.score_item(gold[k],row)["s"]-old[k]["s"]
                gains[rule][groups[k]]+=gold[k]["_w"]*difference
    acceptable=[rule for rule in RULES if sum(x>0 for x in gains[rule].values())>=2
                and min(gains[rule].values(),default=-1.)>=0]
    return max(acceptable,key=lambda r:sum(gains[r].values())) if acceptable else None


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    retrieve=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    statuses=next(p for p in INPUT.rglob("rankings.json") if p.parent.name=="status-update-adjacent")
    st_metrics=json.loads(statuses.with_name("metrics.json").read_text())
    assert sha256(statuses.read_bytes()).hexdigest()==st_metrics["rankings_sha256"]
    st=json.loads(statuses.read_bytes())
    assert sha256(retrieve.read_bytes()).hexdigest()==json.loads(retrieve.with_name("metrics.json").read_text())["sha256"]
    new=json.loads(retrieve.read_bytes())
    raw=json.loads((story/"independent-story-ranks.json").read_text())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score,submission
    from split_by_ids import reader_folds

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    current={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    old={k:score.score_item(g,current[k]) for k,g in gold.items()}
    weights={k:np.sqrt(v["_w"]) for k,v in gold.items()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:str(d)[:10] for p,d in posts.date.items()}
    acquire()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    packets={}
    query,body,annotated,classes=[],[],[],[]
    for row in q.itertuples():
        k=row.Index
        status=row.answer_format=="status"
        ids=unique([*current[k]["evidence"],*(p for pair in zip(raw[k]["raw"],new[k]["dense"]) for p in pair)])[:15]
        if status:
            more=[p for p in st[k]["bridged"] if p not in st[k]["retrieved"]]
            ids=unique([*ids[:11],*more[:21],*ids[11:]])[:31]
        refs=set(gold[k]["_G"]) if k in gold else set()
        training=unique([*ids,*sorted(refs-set(ids))[:4]])
        start=len(query)
        flags=[]
        for p in training:
            assert times[p]<=row.asked_at
            text=excerpt(row.question,posts.at[p,"text"],status)
            norm=text.lower().replace("ё","е")
            cue=[bool(pattern.search(norm)) for pattern in PATTERNS]
            query.append(f"{row.asked_at}. {row.question}"[:420])
            body.append(f"{times[p]}. {text}")
            visible=p in refs
            annotated.append(float(visible))
            answer=gold[k]["answer"] if visible else ""
            label=STATES.index(answer) if status and answer in STATES else -1
            classes.append(label if label>=0 and cue[label] and sum(cue)==1 else -1)
            flags.append(cue)
        packets[k]=dict(ids=ids,inference=list(range(start,start+len(ids))),
                        training=list(range(start,start+len(training))),status=status,cue=flags[:len(ids)])
    result=tok(query,body,padding="max_length",truncation=True,max_length=134,return_tensors="pt")
    annotated=np.asarray(annotated,dtype=np.float32)
    classes=np.asarray(classes,dtype=np.int64)
    print("NTO_PROOF_READY",len(query),int(annotated.sum()),int((classes>=0).sum()),flush=True)

    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    modes=("all_evidence","insert_evidence","status_evidence","status_answer","guarded")
    output={n:base.copy() for n in modes}
    selected=[]
    for f,(fit,held) in enumerate(folds):
        fit_keys=train.index[fit]
        split=GroupShuffleSplit(n_splits=1,test_size=.29,random_state=SEED+f)
        _,cal_ids=next(split.split(fit_keys,groups=groups.loc[fit_keys]))
        cal=fit_keys[cal_ids]
        cal_groups=set(groups.loc[cal])
        inner=[k for k in fit_keys if groups[k] not in cal_groups]
        model=train_model(inner,packets,result,annotated,classes,weights,SEED+2*f)
        proposal=predict(model,cal,packets,result,current)
        rule=select_rule(proposal,cal,groups,gold,old,score)
        selected.append(rule)
        del model
        model=train_model(fit_keys,packets,result,annotated,classes,weights,SEED+2*f+1)
        keys=q.index[held]
        document_scores={}
        predictions=predict(model,keys,packets,result,current,document_scores)
        for k in keys:
            rows={mode:v[0] for mode,v in predictions[k].items()}
            if rule:
                guarded=pick(predictions[k],rule)
                if guarded:
                    rows["guarded"]=guarded
            for mode,row in rows.items():
                output[mode].loc[k]=row["answer"]," ".join(map(str,row["evidence"]))
        for mode,frame in output.items():
            frame.loc[keys].to_csv(OUT/f"fold-{f}-{mode}.csv")
        (OUT/f"fold-{f}-documents.json").write_text(json.dumps(document_scores,sort_keys=True))
        metrics={}
        if f<len(folds)-1:
            for mode,frame in output.items():
                metrics[mode]=score.total([score.score_item(gold[k],dict(
                    answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split())) for k in keys])
            metrics["base"]=score.total([old[k] for k in keys])
        print("NTO_PROOF_FOLD",f,"held",len(keys),"rule",rule,"scores",metrics,flush=True)

    report={"baseline":score.total(old.values()),"seed":SEED,"release":RELEASE,"rules":selected,
            "versions":{"torch":torch.__version__,"transformers":transformers_version,
                        "numpy":np.__version__,"pandas":pd.__version__},"arms":{}}
    report["document_scores"]={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("fold-*-documents.json"))}
    status_items=[k for k in train.index if packets[k]["status"]]
    for mode,frame in output.items():
        files={}
        for part,subset in (("train",train),("test",test)):
            path=OUT/f"{mode}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            assert all(times[int(p)]<=subset.at[k,"asked_at"] for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(base.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        scored={k:score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,g in gold.items()}
        blocks=defaultdict(lambda:np.zeros(2))
        for k,a in old.items():
            blocks[groups[k]]+=a["w"]*np.array([scored[k]["s"]-a["s"],1.])
        block=np.array(list(blocks.values()))
        boot=block[np.random.default_rng(SEED).integers(len(block),size=(1200,len(block)))].sum(1)
        report["arms"][mode]=dict(S=score.total(scored.values()),status=score.total([scored[k] for k in status_items]),
             CI=np.quantile(100*boot[:,0]/boot[:,1],[.025,.975]).tolist(),files=files)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_PROOF_RESULT",{k:m["S"] for k,m in report["arms"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with threadpool_limits(4):
        run()
