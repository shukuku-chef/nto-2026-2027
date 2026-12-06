"""Train a pair ranker for grounded calendar calculations."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch
from torch import nn


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")/"calendar-pair-rank"
SEED = 8519
UNIT = {"день":"days","дни":"days","дней":"days","дня":"days","days":"days",
        "недель":"weeks","недели":"weeks","weeks":"weeks",
        "месяц":"months","месяцев":"months","полных месяцев":"months","months":"months",
        "лет":"years","год":"years","года":"years","years":"years"}
ELAPSED = re.compile(r"прош|отдел|между|с момента|со дня|от момента|с начала|срок|длил|занял|раньше|позже")
REPORT = re.compile(r"сообщ|рассказ|опубликов|публик|писал|написал|объяв")
EXPLICIT = re.compile(r"состоял|прош[её]л|открыт|запущ|заверш|заработ|событи")
ASKED = re.compile(r"(?:к|на|по)\s+(?:дат[еу]|момент|состоянию)|до\s+сегодня|к этому дню")
SYMMETRIC = re.compile(r"между|отделя|разниц|интервал|раньше|позже")
PLAN_QUESTION = re.compile(r"планир|заплан|назнач|намеч|ожида|должн|состоится|откроется|оставал|остал[оись]|до начала",re.I)
PLAN_SOURCE = re.compile(r"планир|заплан|назнач|намеч|ожида|должн|состоится|откроется|стартует|пройдет|будет\s+пров",re.I)
CANCELLED = re.compile(r"отмен|не\s+(?:состоит|откро|пройд|будет)|перенес|отлож",re.I)
TOKEN = re.compile(r"[а-яa-z0-9]{3,}")
BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года день дни дней месяц месяцев лет время после перед прошло полных момент сообщении сообщение публикации новость".split())
E5_REVISION="614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_FILES={
    "onnx/model_qint8_avx512_vnni.onnx":"dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "sentencepiece.bpe.model":"cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def terms(text):
    return {w[:6] for w in TOKEN.findall(text.lower().replace("ё","е")) if w not in STOP}


def overlap(ref,text):
    return len(ref&text)/max(1,len(ref))


def duration(a,b,unit):
    if unit=="days":
        return (b-a).days
    if unit=="weeks":
        return (b-a).days//7
    months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=="months" else months//12


def candidate_dates(row, ids, posts, times, date_mentions, event_roles,semantic=None,prospective=False):
    asked=date.fromisoformat(row.asked_at)
    question=row.question.lower().replace("ё","е")
    left,right=event_roles(question)
    split=left!=right
    scopes=[terms(left),terms(right)]
    whole=terms(row.question)
    report=[bool(REPORT.search(s)) for s in (left,right)]
    event=[bool(EXPLICIT.search(s)) for s in (left,right)]
    candidates=[]
    for pos,pid in enumerate(ids):
        pub=times[pid]
        assert pub<=asked
        text=posts.at[pid,"text"].lower().replace("ё","е")
        tokens=terms(text)
        sentences=[terms(s) for s in BREAK.split(text) if s.strip()][:48]
        document_views=[max(sentences,key=lambda s:overlap(scope,s),default=set()) for scope in scopes]
        seen=set()
        for value,k,kind in date_mentions(text,pub):
            future=value>asked
            surrounding=text[max(0,k-100):k+120]
            if future and (not prospective or not PLAN_QUESTION.search(question) or (value-asked).days>366
                           or not PLAN_SOURCE.search(surrounding) or CANCELLED.search(surrounding)):
                continue
            if (kind!=0 and (kind in (4,5) or abs((value-pub).days)>850)) or (value,kind) in seen:
                continue
            seen.add((value,kind))
            nearby=terms(surrounding)
            features=[]
            for side,(ref,other) in enumerate((scopes,scopes[::-1])):
                context=document_views[side] if kind==0 else nearby
                m=overlap(ref,context)
                n=overlap(other,context)
                lexical=overlap(ref,tokens)
                strength=.57*m+.20*lexical+.13*overlap(whole,context)+.10/(1+pos)
                local=[m,n,m-n,lexical,overlap(whole,context),overlap(whole,tokens),
                          1/(1+pos),np.log1p((asked-pub).days)/8,np.log1p(abs((value-pub).days))/7,
                          kind==0,kind in (1,2),kind==3,report[side],event[side],split,
                          report[side] and kind==0,event[side] and kind in (1,2)]
                if semantic is not None:
                    same,other,overall=semantic[pid][[side,1-side,2]]
                    strength=.71*strength+.19*same+.10*overall+.16*(same-other)
                    local.extend((same,other,same-other,overall,same*max(m,m-n),kind==0 and same>other))
                features.append((strength,context,local))
            candidates.append((value,pid,pub,features))
    if ASKED.search(question) or not split:
        marker=[0.]*17
        marker[-3]=1.
        if semantic is not None:
            marker.extend([0.]*6)
        candidates.append((asked,0,asked,[(0.,set(),marker),(.15,set(),marker)]))
    return candidates,split


def pairs(row, ids, posts, times, helper,semantic=None,prospective=False):
    unit=UNIT[row.unit.lower().strip()]
    date_mentions,event_roles=helper
    dates,split=candidate_dates(row,ids,posts,times,date_mentions,event_roles,semantic,prospective)
    # Keep a date only once per publication on each side.
    endpoints=[]
    for side in range(2):
        unique={}
        for d,p,pub,fts in sorted(dates,key=lambda x:-x[3][side][0]):
            if p==0 and side==0:
                continue
            unique.setdefault((d,p),(d,p,pub,fts[side]))
        endpoints.append(list(unique.values())[:19])
    feat,values,refs=[],[],[]
    units=[unit==op for op in ("days","weeks","months","years")]
    allow_reverse=semantic is not None and bool(SYMMETRIC.search(row.question.lower()))
    for a,l,pl,(ls,lt,lx) in endpoints[0]:
        for b,r,pr,(rs,rt,rx) in endpoints[1]:
            if a==b or (a>b and not allow_reverse):
                continue
            first,last=sorted((a,b))
            q=duration(first,last,unit)
            shared=len(lt&rt)/max(1,min(len(lt),len(rt)))
            days=(last-first).days
            datum=[ls,rs,min(ls,rs),shared,l==r,r==0,pl<=pr,split,days<=14,
                   np.log1p(days)/8,np.log1p(abs((pr-pl).days))/8,*units]
            if semantic is not None:
                datum.append(a<=b)
            feat.append([*lx,*rx,*datum])
            values.append(q)
            refs.append(tuple(dict.fromkeys(p for p in (l,r) if p)))
    if not values:
        return None
    x=np.asarray(feat,dtype=np.float32)
    v=np.asarray(values)
    count=Counter(v.tolist())
    return x,v,refs,np.log(np.asarray([count[int(a)] for a in v],dtype=np.float32)),ids


def labels(packet,item,score):
    if packet is None:
        return None
    _,values,cites,_,_=packet
    ans,_=score.norm(item["answer"],"number")
    if not isinstance(ans,float):
        return None
    same = np.abs(values-ans)<=.01*abs(ans)
    if not same.any():
        return None
    evidence=set(item["_G"])
    backed=np.array([bool(ps) and set(ps)<=evidence for ps in cites])
    partial=np.array([bool(set(ps)&evidence) for ps in cites])
    grades=np.where(backed,1.,np.where(partial,.35,.10)).astype(np.float32)
    return np.where(same,grades,0.)


def train_ranker(indices,packets,targets,weights,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    eligible=[k for k in indices if k in targets]
    dimension=packets[eligible[0]][0].shape[1]
    model=nn.Sequential(nn.Linear(dimension,30),nn.Tanh(),nn.Linear(30,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.08)
    samples={k:(torch.from_numpy(packets[k][0]),torch.from_numpy(packets[k][3]),
                torch.from_numpy(targets[k])) for k in eligible}
    for _ in range(13):
        order=rng.permutation(eligible)
        for start in range(0,len(order),12):
            batch=[]
            for k in order[start:start+12]:
                x, log_duplicates, target=samples[k]
                logits=model(x).flatten()-log_duplicates
                loss=torch.logsumexp(logits,0)-torch.logsumexp(logits[target>0]+target[target>0].log(),0)
                batch.append(loss*weights[k])
            optimizer.zero_grad(set_to_none=True)
            torch.stack(batch).mean().backward()
            optimizer.step()
    return model.eval()


def predict(model,packet,original,offers=None):
    if packet is None:
        return None
    x,values,cites,duplicates,ids=packet
    with torch.inference_mode():
        logits=model(torch.from_numpy(x)).flatten().numpy()
    logits=logits-logits.max()
    p=np.exp(logits-duplicates)
    support=defaultdict(float)
    best={}
    for i,(v,w) in enumerate(zip(values,p)):
        support[v]+=w
        if v not in best or logits[i]>logits[best[v]]:
            best[v]=i
    denominator=sum(support.values())
    order=sorted(support,key=lambda a:-support[a])
    if offers is not None:
        offers.extend((str(a),float(support[a]/denominator),list(map(int,cites[best[a]]))) for a in order[:16])
    z=order[0]
    proofs=list(dict.fromkeys([*cites[best[z]],*ids]))[:5]
    runner=support[order[1]] if len(order)>1 else 0.
    try:
        old=float(original.replace(",","."))
    except ValueError:
        old=None
    old_mass=sum(v for a,v in support.items() if old is not None and abs(a-old)<=.01*abs(old))
    return dict(answer=str(z),evidence=proofs),float((support[z]-runner)/denominator),float((support[z]-old_mass)/denominator)


def download_e5(name,expected):
    root=Path("/kaggle/temp/e5-calendar")
    root.mkdir(exist_ok=True,parents=True)
    target=root/Path(name).name
    if not target.exists():
        tmp=target.with_suffix(target.suffix+".part")
        url=f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{E5_REVISION}/{name}"
        subprocess.run(["curl","--http1.1","-fsSL","--retry","3","--connect-timeout","20","--max-time","360",
                        "-o",str(tmp),url],check=True)
        tmp.replace(target)
    with target.open("rb") as file:
        assert file_digest(file,"sha256").hexdigest()==expected,name
    return target


def encode_roles(phrases):
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        subprocess.run([sys.executable,"-m","pip","install","-q","onnxruntime==1.32.0"],check=True)
        import onnxruntime as ort
    import sentencepiece
    with ThreadPoolExecutor(2) as pool:
        paths=list(pool.map(lambda p:download_e5(*p),E5_FILES.items()))
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    model=ort.InferenceSession(str(paths[0]),sess_options=options,providers=["CPUExecutionProvider"])
    tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(paths[1]))
    encoded=tokenizer.encode([f"query: {p}" for p in phrases],num_threads=2)
    result=[]
    for start in range(0,len(encoded),24):
        pieces=[[0]+[v+1 if v else 3 for v in x[:118]]+[2] for x in encoded[start:start+24]]
        ids=np.ones((len(pieces),max(map(len,pieces))),dtype=np.int64)
        for i,piece in enumerate(pieces):
            ids[i,:len(piece)]=piece
        mask=(ids!=1).astype(np.int64)
        inputs=dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids))
        value=model.run(None,{p.name:inputs[p.name] for p in model.get_inputs()})[0]
        mean=(value*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
        result.append(mean/np.linalg.norm(mean,axis=1,keepdims=True).clip(1e-8))
    return np.vstack(result).astype(np.float32)


def role_sources(cases, questions, posts, event_roles):
    path=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b/e5-vectors.npy"
    vectors=np.load(path,mmap_mode="r")
    assert len(vectors)==len(questions)+len(posts) and posts.index.is_unique
    corpus=vectors[len(questions):]
    phrases=[s for row in cases for s in event_roles(row.question)]
    queries=encode_roles(phrases)
    assert queries.shape[1]==corpus.shape[1]
    ids=posts.index.to_numpy()
    day=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    loc={p:i for i,p in enumerate(ids)}
    for i,row in enumerate(cases):
        index=questions.index.get_loc(row.Index)
        pair=queries[2*i:2*i+2]
        kernel=np.vstack((pair,vectors[index])).astype(np.float32)
        score=corpus@kernel.T
        visible=np.flatnonzero(day<=np.datetime64(row.asked_at))
        found=[]
        for side in range(2):
            strength=.66*score[:,side]+.34*score[:,2]+.16*(score[:,side]-score[:,1-side])
            n=min(64,len(visible))
            if not n:
                found.append([])
                continue
            cand=visible[np.argpartition(-strength[visible],n-1)[:n]]
            first=cand[np.lexsort((cand,-strength[cand]))]
            picks=[]
            counts=Counter()
            for j in first:
                if counts[day[j]]>=2:
                    continue
                picks.append(int(ids[j]))
                counts[day[j]]+=1
                if len(picks)==8:
                    break
            found.append(picks)
        yield row,found,score,loc


def run(use_roles=False,use_background=False,use_trained=False,use_prospective=False):
    global OUT
    assert not (use_roles and use_background)
    assert not use_trained or use_background
    assert not use_prospective or use_trained
    if use_roles:
        OUT=OUT.with_name("calendar-e5-roles")
    elif use_background:
        OUT=OUT.with_name("calendar-trained-background" if use_trained else "calendar-background")
    if use_prospective:
        OUT=OUT.with_name("calendar-prospective-intervals")
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    retr=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    source=json.loads(retr.with_name("metrics.json").read_text())
    assert sha256(retr.read_bytes()).hexdigest()==source["sha256"]
    new=json.loads(retr.read_text())
    old=json.loads((story/"independent-story-ranks.json").read_text())
    if use_background:
        name="trained-background-merge" if use_trained else "background-merge"
        merged=next(p for p in INPUT.rglob("ranks.json") if p.parent.name==name)
        payload=merged.read_bytes()
        background_hash=sha256(payload).hexdigest()
        assert background_hash==json.loads(merged.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
        background=json.loads(payload)
        assert set(background)==set(old)
    sys.path[:0]=[str(data),str(next(INPUT.rglob("quantities.py")).parent),str(next(INPUT.rglob("compact_pointer.py")).parent),
                  str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from quantities import dates as date_mentions
    from compact_pointer import events
    from split_by_ids import reader_folds
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    groups=read(data/"train_groups.csv").group.loc[train.index]
    all_q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    archive=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    cases=[r for r in all_q.itertuples() if r.answer_format=="number" and r.unit.lower().strip() in UNIT
           and (ELAPSED.search(r.question.lower()) or (use_prospective and PLAN_QUESTION.search(r.question)))]
    packets={n:{} for n in ("raw","previous","expanded")}
    if use_roles:
        packets.update(role_search={},training={})
        for row,found,sim,loc in role_sources(cases,all_q,posts,events):
            k=row.Index
            a,b,c=old[k]["raw"],old[k]["expansion"],new[k]["dense"]
            merged=list(dict.fromkeys(p for x in zip(b,c) for p in x))
            baseline=list(dict.fromkeys([*a[:8],*merged]))[:24]
            candidates=list(dict.fromkeys([*a[:8],*(p for pair in zip(*found) for p in pair),*merged]))[:24]
            supported=[p for p in gold[k]["_G"] if times[p]<=date.fromisoformat(row.asked_at)] if k in gold else []
            enriched=list(dict.fromkeys([*supported[:10],*candidates]))[:30]
            for setting,ids in (("previous",b[:14]),("expanded",baseline),("role_search",candidates),("training",enriched)):
                packets[setting][k]=pairs(row,ids,posts,times,(date_mentions,events),{p:sim[loc[p]] for p in ids})
    else:
        for row in cases:
            k=row.Index
            a,b,c=old[k]["raw"],old[k]["expansion"],new[k]["adapted"]
            alternate=list(dict.fromkeys(p for x in zip(b,c) for p in x))
            plans=(("raw",a[:14]),("previous",b[:14]),("expanded",alternate[:14]))
            if use_background:
                previous=background[k]["raw"][:24]
                expanded=background[k]["background"][:24]
                assert len(previous)==len(expanded)==24
                if use_prospective:
                    previous=expanded
                plans=(("raw",new[k]["dense"][:24]),("previous",previous),("expanded",expanded))
            for name,ids in plans:
                packets[name][k]=pairs(row,ids,posts,times,(date_mentions,events),
                                       prospective=use_prospective and name=="expanded")
    training=packets["training" if use_roles else "raw"]
    fresh=packets["role_search" if use_roles else "raw"]
    targets={k:y for k,packet in training.items() if k in gold and (y:=labels(packet,gold[k],score)) is not None}
    weight={k:np.sqrt(v["_w"]) for k,v in gold.items()}
    print("NTO_PAIRS_PACKETS",len(cases),len(targets),flush=True)
    origin={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in archive.iterrows()}
    modes=("previous","expanded","role_search") if use_roles else ("previous","expanded")
    v={n:dict(origin) for n in (*modes,"merged")}
    scores={k:score.score_item(item,origin[k])["s"] for k,item in gold.items()}
    thresholds=[(a,b) for a in (.06,.12,.21,.33,.48) for b in (.05,.12,.24)]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(all_q))))
    picked=[]
    all_offers={}
    final_mode="role_search" if use_roles else "expanded"
    for fold,(fit,held) in enumerate(folds):
        ids=train.index[fit]
        comparisons=[]
        for inner,valid in GroupKFold(2).split(ids,groups=groups.loc[ids]):
            model=train_ranker(ids[inner],training,targets,weight,SEED+fold)
            gain=Counter()
            for k in ids[valid].intersection(fresh):
                candidate=predict(model,fresh[k],origin[k]["answer"])
                if candidate is None:
                    continue
                ans,lead,delta=candidate
                delta_s=(score.score_item(gold[k],ans)["s"]-scores[k])*gold[k]["_w"]
                for t in thresholds:
                    if lead>=t[0] and delta>=t[1]:
                        gain[t]+=delta_s
            comparisons.append(gain)
        permitted=[t for t in thresholds if min(g[t] for g in comparisons)>0]
        threshold=max(permitted,key=lambda t:sum(g[t] for g in comparisons)) if permitted else None
        main=train_ranker(ids,training,targets,weight,SEED+fold+90)
        for k in all_q.index[held].intersection(fresh):
            for variant in modes:
                offered=all_offers.setdefault(k,[]) if (use_roles or use_background) and variant==final_mode else None
                result=predict(main,packets[variant][k],origin[k]["answer"],offered)
                if result is None:
                    continue
                ans,lead,delta=result
                v[variant][k]=ans
                if variant==final_mode and threshold and lead>=threshold[0] and delta>=threshold[1]:
                    v["merged"][k]=ans
        picked.append(threshold)
        print("NTO_PAIR_FOLD",fold,threshold,flush=True)

    summary={"choices":picked,"retrieval_sha256":source["sha256"],"answers":{},"coverage":{}}
    if use_roles:
        summary["E5_revision"]=E5_REVISION
    if use_background:
        summary["background_sha256"]=background_hash
    if use_roles or use_background:
        blob=json.dumps(all_offers,sort_keys=True).encode()
        (OUT/("candidate-roles.json" if use_roles else "candidates.json")).write_bytes(blob)
        summary["candidate_sha256"]=sha256(blob).hexdigest()
    scope=[r.Index for r in cases if r.Index in gold]
    if use_prospective:
        timing=[r.Index for r in cases if r.Index in gold and PLAN_QUESTION.search(r.question)]
        summary["prospective_scope"]={m:dict(n=len(timing),hit=sum(labels(packets[m][k],gold[k],score) is not None
                                                          for k in timing)) for m in modes}
    for name in modes:
        candidates=packets[name]
        verified={k:y for k in scope if (y:=labels(candidates[k],gold[k],score)) is not None}
        truth=list(verified)
        summary["coverage"][name]={"all":len(scope),"hit":len(truth),
              "both_sources":sum(bool((y==1.).any()) for y in verified.values()),
              "two_distinct_sources":sum(any(grade==1. and len(set(refs))==2
                                            for grade,refs in zip(y,candidates[k][2],strict=True)) for k,y in verified.items()),
              "mean_documents":float(np.mean([len(candidates[k][4]) for k in scope if candidates[k] is not None])),
              "weighted":sum(gold[k]["_w"] for k in truth)/sum(gold[k]["_w"] for k in scope)}
    for name,table in (("archive",origin),*v.items()):
        record={"all":score.total([score.score_item(gold[k],table[k]) for k in train.index]),
                "scope":score.summarize([score.score_item(gold[k],table[k]) for k in scope])}
        if name!="archive":
            for part,frame in (("train",train),("test",test)):
                result=pd.DataFrame([table[k] for k in frame.index],index=frame.index)
                assert all(times[p]<=date.fromisoformat(frame.at[k,"asked_at"]) for k,row in result.iterrows() for p in row.evidence)
                result.evidence=result.evidence.map(lambda ids:" ".join(map(str,ids)))
                output=OUT/f"{name}-{part}.csv"
                result.to_csv(output)
                assert not submission.validate_rows(submission.read_csv(output,["qid","answer","evidence"],exact=True),
                        submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
                if part=="test":
                    assert result.index.equals(read(data/"sample_submission.csv").index)
                record[part]=dict(changes=int(result.ne(archive.loc[frame.index]).any(axis=1).sum()),sha256=sha256(output.read_bytes()).hexdigest())
        summary["answers"][name]=record
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2))
    print("NTO_PAIR_RESULT",summary["coverage"],{a:v["all"] for a,v in summary["answers"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        run()
