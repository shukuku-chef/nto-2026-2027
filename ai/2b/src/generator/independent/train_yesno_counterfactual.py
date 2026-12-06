"""Verify yes/no claims with and without synthetic changes to supported facts."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer,__version__ as transformers_version

from train_proof_reader import MODEL,RELEASE,acquire,excerpt,read,take


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/yesno-counterfactual")
SEED = 2913
LABELS = ("yes","no","promised","no_info")
PLAIN_INTEGER = re.compile(r"(?<![\w.,+-])\d+(?:[ \xa0\u202f]\d{3}(?!\d))*(?!\w|[.,]\d)")
COMPARED = re.compile(r"\b(?:не|до|после|когда|более|менее|около|примерно|минимум|максимум)\b|\bпо состоянию")
INEXACT = re.compile(r"\b(?:почти|свыше|порядка|от|округлен\w*|ориентировочно|около|примерно|планиру\w*|"
                     r"ожида\w*|предварительн\w*|ежегодно|обычно|до|после|может|долж\w*)\b|\d\s*[-–—]\s*\d")
MONTH = re.compile(r"^\s+(?:январ|февра|март|апрел|мая|июн|июл|авгус|сентябр|октябр|ноябр|декабр)")
UNIT = re.compile(r"^\s+(?:рубл|руб\b|тыс|млрд|млн|процент|километр|метр|кв\.|дн|лет|год|"
                  r"штук|человек|людей|жител|посетител|билет|балл|медал|тонн)")
YEAR = re.compile(r"\b20\d\d\b")
SCALE_WORDS = {"тыс","млн","млр"}


def unique(values):
    return list(dict.fromkeys(values))


def compact(span):
    return int(re.sub(r"\s","",span))


def measure_prefix(text):
    match=UNIT.match(text)
    if not match:
        return ()
    tail=[w[:3] for w in re.findall(r"[а-я]{3,}",text[:30])]
    if not tail:
        return ()
    length=2 if tail[0] in SCALE_WORDS else 1
    return tuple(tail[:length])


def substitution(question,proof,asked):
    text=question.lower().replace("ё","е")
    if COMPARED.search(text):
        return []
    mentions=list(PLAIN_INTEGER.finditer(text))
    if len(mentions)!=1:
        return []
    marker=mentions[0]
    original=compact(marker[0])
    suffix=text[marker.end():marker.end()+23]
    year=bool(YEAR.fullmatch(marker[0]))
    day=bool(not year and 1<=original<=31 and MONTH.match(suffix))
    if not (year or day or UNIT.match(suffix)):
        return []
    proof=proof.lower().replace("ё","е")
    patterns=list(PLAIN_INTEGER.finditer(proof))
    visible={compact(p[0]) for p in patterns}
    type_key=MONTH.match(suffix)[0].strip()[:3] if day else measure_prefix(suffix)
    def matching(p):
        if compact(p[0])!=original:
            return False
        tail=proof[p.end():p.end()+30]
        if year:
            return bool(re.match(r"\s*-?м?\s*(?:г(?:од|\.)|[.!?])",tail))
        if day:
            match=MONTH.match(tail)
            return bool(match and match[0].strip()[:3]==type_key)
        return measure_prefix(tail)==type_key
    if not any(matching(p) for p in patterns):
        return []
    if year:
        alternatives=[n for n in (original-1,original+1,original-2,original+2) if 2001<=n<=int(asked[:4])]
    elif day:
        alternatives=[n for n in (original-3,original+3,original-6,original+6) if 1<=n<=28]
    else:
        alternatives=[round(original*factor) for factor in (.84,1.16,.72,1.28)]
    valid=[n for n in unique(alternatives) if n>0 and n not in visible and n!=original]
    separator=next((x for x in marker[0] if x.isspace()),None)
    altered=[]
    for candidate in valid[:2]:
        value=f"{candidate:,}".replace(",",separator) if separator else str(candidate)
        altered.append(question[:marker.start()]+value+question[marker.end():])
    return altered


def source_claims(text,asked):
    claims=[]
    for raw in re.split(r"(?<=[.!?])\s+|\n+",text):
        sentence=raw.strip().rstrip(".")
        words=sentence.split()
        if not (6<=len(words)<=20 and len(sentence)<=136 and sentence[:1].isalpha()):
            continue
        if INEXACT.search(sentence.lower().replace("ё","е")) or any(symbol in sentence for symbol in "?\"«»:;"):
            continue
        question=f"Верно ли, что {sentence[:1].lower()}{sentence[1:]}?"
        alternatives=substitution(question,sentence+".",asked)
        if alternatives:
            claims.append((question,alternatives[0],sentence))
        if len(claims)==2:
            break
    return claims


class Verifier(nn.Module):
    def __init__(self, learn_support):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(MODEL,local_files_only=True,add_pooling_layer=False)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[0].requires_grad_(False)
        outputs=len(LABELS)+int(learn_support)
        self.head=nn.Sequential(nn.Dropout(.12),nn.Linear(self.encoder.config.hidden_size,outputs))

    def forward(self,batch):
        return self.head(self.encoder(**batch).last_hidden_state[:,0])


def train_model(allowed,sets,encoded,target,kind,weight,synthetic,seed, learn_support=False):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    verifier=Verifier(learn_support)
    optimizer=torch.optim.AdamW((p for p in verifier.parameters() if p.requires_grad),lr=3e-5,weight_decay=.025)
    rows=[i for k in allowed for i in sets[k] if (synthetic or not kind[i]) and (learn_support or target[i]>=0)]
    for epoch in range(3):
        verifier.train()
        order=rng.permutation(rows)
        losses=[]
        for start in range(0,len(order),24):
            batch=order[start:start+24]
            logits=verifier(take(encoded,batch))
            y=torch.from_numpy(target[batch])
            multiplier=torch.from_numpy(weight[batch])
            labeled=y>=0
            losses_per_row=F.cross_entropy(logits[:,:len(LABELS)],y,ignore_index=-1,reduction="none")
            value=(losses_per_row*multiplier).sum()/multiplier[labeled].sum().clamp_min(.01)
            if learn_support:
                supported=(labeled & y.ne(LABELS.index("no_info"))).float()
                loss=F.binary_cross_entropy_with_logits(logits[:,-1],supported,reduction="none")
                value+=.55*(loss*multiplier).sum()/multiplier.sum()
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(verifier.parameters(),1.)
            optimizer.step()
            losses.append(float(value.detach()))
        print("NTO_YESNO_FACT_EPOCH",seed,int(synthetic),epoch+1,len(rows),round(float(np.mean(losses)),5),flush=True)
    return verifier.eval()


def predict(model,keys,contexts,encoded,current, strict_evidence=False):
    positions=unique(i for k in keys for i,_ in contexts[k])
    scores={}
    with torch.inference_mode():
        for i in range(0,len(positions),48):
            part=positions[i:i+48]
            logits=model(take(encoded,part))
            norm=logits[:,:len(LABELS)].softmax(-1).numpy()
            support=logits[:,-1].sigmoid().numpy() if logits.shape[1]>len(LABELS) else np.ones(len(part))
            scores.update(zip(part,zip(norm,support,strict=True),strict=True))
    output={}
    for k in keys:
        items=contexts[k]
        probs,support=zip(*(scores[i] for i,_ in items),strict=True)
        probs=np.array(probs)
        support=np.array(support)
        weights=np.array([1/(1+.24*j) for j in range(len(items))])
        weights*=np.maximum(support,.03)**2
        mean=(probs*weights[:,None]).sum(0)/weights.sum()
        z=int(mean.argmax())
        before=current[k]["answer"]
        row=int((probs[:,z]*support).argmax())
        refs=items[row][1] if strict_evidence else unique([*items[row][1],*current[k]["evidence"]])[:5]
        answer=LABELS[z]
        pred=dict(answer=answer,evidence=[] if answer=="no_info" else refs)
        separation=mean[z]-(mean[LABELS.index(before)] if before in LABELS else np.partition(mean,-2)[-2])
        eligible=probs.argmax(1)==z
        votes=int(np.sum(eligible))
        allow=answer!=before and float(mean[z])>=.64 and separation>=.24 and votes>=max(2,len(items)-1)
        if model.head[-1].out_features>len(LABELS):
            votes=int(np.sum(eligible & (support>=.52)))
            strong_pair=support[row]>=.82 and probs[row,z]>=.83 and separation>=.40
            allow=answer!=before and mean[z]>=.67 and separation>=.24 and (votes>=2 or strong_pair)
        output[k]=pred,bool(allow),[float(x) for x in mean]
    return output


def run(use_source_claims=False, learn_support=False):
    out_dir=OUT.with_name("yesno-source-support" if learn_support else "yesno-source-claims") if use_source_claims else OUT
    out_dir.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    fresh=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    expected=json.loads(fresh.with_name("metrics.json").read_bytes())["sha256"]
    assert sha256(fresh.read_bytes()).hexdigest()==expected
    recent=json.loads(fresh.read_bytes())
    old_ranks={} if use_source_claims else json.loads((story/"independent-story-ranks.json").read_bytes())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score,submission
    from split_by_ids import reader_folds

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    current={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in origin.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:str(d)[:10] for p,d in posts.date.items()}
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    old={k:score.score_item(g,current[k]) for k,g in gold.items()}
    acquire()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)

    questions,passages,target,kind,weight=[],[],[],[],[]
    contexts,fit_sets={},{}
    synthetic_counts=Counter()

    def add(question,doc,label,sw,is_synthetic=False):
        index=len(target)
        questions.append(question)
        passages.append(doc)
        target.append(label)
        weight.append(sw)
        kind.append(is_synthetic)
        return index

    for row in q.itertuples():
        if row.answer_format!="yesno":
            continue
        k=row.Index
        weight_source=recent[k]["dense"]
        if use_source_claims:
            retrieved=weight_source[:10]
        else:
            retrieved=unique([*current[k]["evidence"],*(p for pair in zip(old_ranks[k]["raw"],weight_source) for p in pair)])[:9]
        confirmed=gold[k]["_G"] if k in gold else []
        all_ids=unique([*retrieved,*confirmed])
        assert all(times[p]<=row.asked_at for p in all_ids)
        cache={p:excerpt(row.question,posts.at[p,"text"],True) for p in all_ids}
        header=f"{row.asked_at}. "

        def proof(ids):
            return " [SEP] ".join(f"{times[p]}. {cache[p]}" for p in ids)

        inference=[]
        layout=tuple((p,p+1) for p in range(0,10,2)) if use_source_claims else ((0,1),(0,2),(2,3),(4,5),(6,7))
        for grouping in layout:
            ids=[retrieved[i] for i in grouping if i<len(retrieved)]
            if ids:
                inference.append((add(header+row.question,proof(ids),-1,0.),ids))
        contexts[k]=inference
        if k not in gold:
            continue
        label=LABELS.index(gold[k]["answer"])
        sw=float(np.sqrt(gold[k]["_w"]))
        targets=[]
        for ids in (confirmed[:2],unique([*confirmed[:1],*retrieved[:2]])[:2]):
            if ids and (confirmed or label==LABELS.index("no_info")):
                target_index=add(header+row.question,proof(ids),label,sw)
                targets.append(target_index)
        if learn_support and confirmed:
            checks=[ids for _,ids in inference if not set(ids)&set(confirmed)][:2]
            for ids in checks:
                targets.append(add(header+row.question,proof(ids),-1,sw*.55))
        if use_source_claims and confirmed:
            available=2
            for p in confirmed[:2]:
                for true_claim,false_claim,sentence in source_claims(posts.at[p,"text"],row.asked_at)[:available]:
                    fact=f"{times[p]}. {sentence}."
                    lengths=tokenizer([header+true_claim,header+false_claim],[fact,fact],return_length=True)["length"]
                    if max(lengths)>154:
                        continue
                    targets.extend((add(header+true_claim,fact,0,sw*.36,True),
                                    add(header+false_claim,fact,1,sw*.36,True)))
                    synthetic_counts[k]+=2
                    available-=1
        elif label==0 and confirmed:
            plain=" ".join(cache[p] for p in confirmed[:2])
            for challenge in substitution(row.question,plain,row.asked_at):
                targets.append(add(header+challenge,proof(confirmed[:2]),1,sw*.58,True))
                synthetic_counts[k]+=1
        fit_sets[k]=targets
    tokens=tokenizer(questions,passages,padding="max_length",truncation=True,max_length=154,return_tensors="pt")
    target=np.asarray(target,dtype=np.int64)
    kind=np.asarray(kind,dtype=bool)
    weight=np.asarray(weight,dtype=np.float32)
    print("NTO_YESNO_FACT_READY",len(contexts),sum(synthetic_counts.values()),len(synthetic_counts),flush=True)

    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    comparison=(("answer",True,False),("support",True,True)) if learn_support else (("real",False,False),("augmented",True,False))
    arms={f"{name}_{policy}":origin.copy() for name,_,_ in comparison for policy in ("direct","guarded")}
    scores={}
    for fold,(fit,held) in enumerate(folds):
        training=[k for k in train.index[fit] if k in fit_sets]
        keys=q.index[held].intersection(contexts)
        assert not set(groups.loc[training])&set(groups.loc[keys.intersection(train.index)])
        for label,augmented,support_head in comparison:
            model=train_model(training,fit_sets,tokens,target,kind,weight,augmented,SEED+fold,support_head)
            results=predict(model,keys,contexts,tokens,current,strict_evidence=learn_support)
            for k,(pred,allow,norm) in results.items():
                scores.setdefault(k,{})[label]=(pred,allow,norm)
                values=pred["answer"]," ".join(map(str,pred["evidence"]))
                arms[f"{label}_direct"].loc[k]=values
                if allow:
                    refs=pred["evidence"]
                    if learn_support and pred["answer"]!="no_info":
                        refs=unique([*refs,*current[k]["evidence"]])[:5]
                    arms[f"{label}_guarded"].loc[k]=pred["answer"]," ".join(map(str,refs))
        for name,frame in arms.items():
            frame.loc[keys].to_csv(out_dir/f"fold-{fold}-{name}.csv")
        changes={name:int(frame.loc[keys].answer.ne(origin.loc[keys].answer).sum()) for name,frame in arms.items()}
        print("NTO_YESNO_FACT_FOLD",fold,len(keys),changes,flush=True)
    report={"baseline":score.total(old.values()),"synthetic":sum(synthetic_counts.values()),"story_questions":len(synthetic_counts),
            "synthetic_groups":len({groups[k] for k in synthetic_counts}),"release":RELEASE,"seed":SEED,
            "source_claims":use_source_claims,"learn_support":learn_support,
            "versions":{"torch":torch.__version__,"transformers":transformers_version,
                        "numpy":np.__version__,"pandas":pd.__version__},"arms":{}}
    scope=train.index.intersection(contexts)
    readers={}
    for name,pred in arms.items():
        files={}
        for part,subset in (("train",train),("test",test)):
            path=out_dir/f"{name}-{part}.csv"
            out=pred.loc[subset.index]
            out.to_csv(path)
            assert all(times[int(p)]<=subset.at[k,"asked_at"] for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(origin.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after={k:score.score_item(g,dict(answer=pred.at[k,"answer"],evidence=pred.at[k,"evidence"].split()))
               for k,g in gold.items()}
        readers[name]=after
        blocks=defaultdict(lambda:np.zeros(2))
        for k,r in old.items():
            blocks[groups[k]]+=r["w"]*np.array([after[k]["s"]-r["s"],1.])
        b=np.array(list(blocks.values()))
        resample=b[np.random.default_rng(SEED).integers(len(b),size=(1200,len(b)))].sum(1)
        report["arms"][name]=dict(S=score.total(after.values()),yesno=score.total([after[k] for k in scope]),
             CI=np.quantile(100*resample[:,0]/resample[:,1],[.025,.975]).tolist(),files=files)
    delta="support_gain" if learn_support else "augmentation"
    report[delta]={}
    control,experiment=[spec[0] for spec in comparison]
    for policy in ("direct","guarded"):
        baseline=readers[f"{control}_{policy}"]
        updated=readers[f"{experiment}_{policy}"]
        blocks=defaultdict(lambda:np.zeros(2))
        for k,r in baseline.items():
            blocks[groups[k]]+=r["w"]*np.array([updated[k]["s"]-r["s"],1.])
        b=np.array(list(blocks.values()))
        resample=b[np.random.default_rng(SEED).integers(len(b),size=(1200,len(b)))].sum(1)
        report[delta][policy]=dict(S=score.total(updated.values())-score.total(baseline.values()),
            CI=np.quantile(100*resample[:,0]/resample[:,1],[.025,.975]).tolist())
    blob=json.dumps(scores,sort_keys=True).encode()
    (out_dir/"predictions.json").write_bytes(blob)
    report["predictions_sha256"]=sha256(blob).hexdigest()
    (out_dir/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_YESNO_FACT_RESULT",{k:m["S"] for k,m in report["arms"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-claims",action="store_true")
    parser.add_argument("--support-aware",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with threadpool_limits(4):
        run(args.source_claims or args.support_aware,args.support_aware)
