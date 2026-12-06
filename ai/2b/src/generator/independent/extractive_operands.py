"""Extract typed spans with Russian QA and calculate intervals from two endpoints."""
from collections import Counter, defaultdict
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


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"extractive-operands"
MODEL_DIR=Path("/kaggle/temp")/"rubert-extractive"
MODEL="sad-bkt/rubert-finetuned-squad"
REVISION="e88afabb0249e1ac928cd645f755c3adbee7fbee"
MODEL_SHA="44e1bc74f20af01f8814e32d28b119932eb7d7a0e0a740fa79482b1afe90a801"
FILES=("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","model.safetensors")
SEED=5201
MONTHS="января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
ELAPSED=re.compile(r"прош|отдел|между|с момента|со дня|от момента|с начала|срок|длил|занял")
REPORT=re.compile(r"опубликов|публикац|сообщ|рассказ|написа|объяв")
DATEISH=re.compile(r"\d{4}-\d\d-\d\d|\b(?:сегодня|вчера|завтра|позавчера|послезавтра)\b")
FUTURE_EVENT=re.compile(r"планир|запланир|назнач|намеч|состоитс|откроет|пройдет|начнет|завершит|стартует|появится|\bбудет\b")
WITHDRAWN=re.compile(r"отмен|не состоится|проводиться не будет|перенесен(?:о|а)?\s+с")
BREAK=re.compile(r"(?<=[.!?])\s+|\n+")
CHOICE_LABEL=re.compile(r"^[abcdабвг]\s*[:.)]\s*",re.I)
OPTION_TOKEN=re.compile(r"\d+(?:[ \xa0\u202f]\d{3}(?!\d))*(?:[.,]\d+)?|[а-яa-z]+")
SCALE_TOKEN={"тыс":"тыс","тысяч":"тыс","млн":"млн","миллион":"млн","млрд":"млрд","миллиард":"млрд"}
STATUS_CUE={label:re.compile(rf"\b(?:{pattern})\b") for label,pattern in {
    "done":r"состоял(?:ся|ась|ось|ись)|прош(?:ел|ла|ло|ли)|открыл(?:ся|ась|ось|ись)|открыли|завершили|запустили",
    "promised":r"планиру\w*|запланир\w*|состоится|пройдет|откроет\w*|назначен\w*|намеч\w*",
    "postponed":r"перенос(?:ится|ят|е|ом)?|перенес(?:ли|ен\w*)|сдвин(?:ули|ут\w*)|отлож(?:или|ен\w*)",
    "cancelled":r"отмен(?:или|ен\w*|яется|ят)|не\s+состоится|не\s+пройдет|проводиться\s+не\s+будет",
}.items()}
NEGATIVE_CUE=re.compile(r"\b(?:не|вряд\s+ли|если|может|возможно)\s+(?:\w+\s+){0,2}$")
COMPARE_HEADING=re.compile(r"\bразниц\w*\s+(?:(?:между|в|по)\s+)?")
COMPARE_AMOUNT=re.compile(r"\b(?:на\s+сколько|насколько)\b")
COMPARE_VERB=re.compile(r"\s+(?:больше|меньше|выше|ниже|превыша\w*|превыс\w*),?\s+(?:чем\s+)?")
COMPARE_CHANGE=re.compile(r"увелич|уменьш|сниз|сократ|измен|вырос|повыси|подня|понизи")
UNITS={"дней":"days","дни":"days","день":"days","дня":"days","суток":"days","days":"days",
       "недель":"weeks","недели":"weeks","weeks":"weeks","месяц":"months","месяцев":"months",
       "полных месяцев":"months","months":"months","лет":"years","год":"years","года":"years","years":"years"}


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def unique(ids):
    return list(dict.fromkeys(ids))


def comparison_sides(question):
    head=re.split(r"[?!]|\b(?:ответьте|округлите|укажите)\b",question.lower(),maxsplit=1)[0]
    head=head.replace("ё","е")
    between=COMPARE_HEADING.search(head)
    if between:
        parts=re.split(r",?\s+и\s+",head[between.end():],maxsplit=1)
    else:
        amount=COMPARE_AMOUNT.search(head)
        if not amount:
            return None
        body=head[amount.end():]
        parts=re.split(r",?\s+чем\s+",body,maxsplit=1)
        if len(parts)==1:
            parts=COMPARE_VERB.split(body,maxsplit=1)
        if len(parts)==1 and COMPARE_CHANGE.search(body):
            return (f"{body.strip()}. Каким было значение до изменения?",
                    f"{body.strip()}. Каким стало значение после изменения?")
    parts=[p.strip(" ,.:-") for p in parts]
    if len(parts)!=2 or min(len(p.split()) for p in parts)<2:
        return None
    return tuple(f"Какое значение указано для величины {p}?" for p in parts)


def option_tokens(text):
    tokens=[]
    for m in OPTION_TOKEN.finditer(text.lower().replace("ё","е")):
        word=m[0]
        if word[0].isdigit():
            word=re.sub(r"\s","",word).replace(",",".")
            if "." in word:
                word=word.rstrip("0").rstrip(".")
        else:
            scale=next((v for stem,v in SCALE_TOKEN.items() if word==stem or len(stem)>4 and word.startswith(stem)),None)
            word=scale or word[:5]
        tokens.append((word,m.start(),m.end()))
    return tokens


def option_spans(text,options,relaxed=False):
    tokens=option_tokens(text)
    normalized=[x[0] for x in tokens]
    phrases=[[x[0] for x in option_tokens(CHOICE_LABEL.sub("",v).strip())] for v in options]
    matches=[]
    for label,key in zip("abcd",phrases,strict=True):
        if not key:
            continue
        n=len(key)
        matches.extend((label,tokens[i][1],tokens[i+n-1][2])
                       for i in range(len(tokens)-n+1) if normalized[i:i+n]==key)
        if not relaxed or n<2:
            continue
        signature={w for w in key if len(w)>=4 or w[0].isdigit()}
        rivals={w for choice,v in zip("abcd",phrases) if choice!=label for w in v}
        distinctive=signature-rivals
        required={w for w in signature if w[0].isdigit()}
        scales=set(key)&set(SCALE_TOKEN.values())
        for i,word in enumerate(normalized):
            if word not in distinctive:
                continue
            start=max(0,i-min(n,5))
            stop=min(len(tokens),i+min(n,5)+1)
            overlap=signature.intersection(normalized[start:stop])
            if not required<=overlap or len(overlap)<max(2,.60*len(signature)):
                continue
            hit=[j for j in range(start,stop) if normalized[j] in overlap]
            local=set(normalized[hit[0]:hit[-1]+1])&set(SCALE_TOKEN.values())
            if required and local!=scales:
                continue
            matches.append((label,tokens[hit[0]][1],tokens[hit[-1]][2]))
    return unique(matches)


def status_spans(text,pub,cutoff,dates):
    mentions=[]
    for label,pattern in STATUS_CUE.items():
        for cue in pattern.finditer(text):
            context=text[max(0,cue.start()-49):cue.start()]
            if NEGATIVE_CUE.search(context):
                continue
            if label=="done":
                nearby=text[max(0,cue.start()-42):cue.end()+56]
                times=[d for d,_,kind in dates(nearby,pub) if kind in (1,2)]
                if times and all(t>cutoff for t in times):
                    continue
            mentions.append((label,cue.start(),cue.end()))
    return mentions


def context(text,question,pub,stems,positions=False):
    q=stems(question)
    lines=[x.strip() for x in BREAK.split(text) if x.strip()]
    picks=sorted(range(len(lines)),key=lambda i:(-len(q&stems(lines[i])),i))[:3]
    lead=f"Дата публикации: {pub.day} {MONTHS[pub.month-1]} {pub.year}. "
    translation=str.maketrans({"\xa0":" ","\u202f":" ","\u2009":" "})
    snippet=(lead+" ".join(lines[i][:230] for i in sorted(picks))).lower().replace("ё","е").translate(translation)
    if not positions:
        return snippet
    bounds=[]
    start=len(lead)
    for i in sorted(picks):
        end=start+len(lines[i][:230].lower())
        bounds.append((start,end,i))
        start=end+1
    return snippet,bounds


def spans(text,mode,pub,cutoff,unit,helpers,announced=False):
    quantity,dates,pattern=helpers
    if mode=="number":
        return [(str(int(v)) if v==int(v) else format(v,".9g"),a,b)
                for v,a,b in quantity(text,unit) if abs(v)<1e11]
    named={m.start():m for m in pattern.finditer(text)}
    boundaries={p:m.end() for p,m in named.items()}
    boundaries.update({m.start():m.end() for m in DATEISH.finditer(text)})
    result=[]

    def upcoming(when,start,end):
        if not announced or not 0<(when-cutoff).days<=370:
            return False
        nearby=text[max(0,start-48):end+45]
        return bool(FUTURE_EVENT.search(nearby) and not WITHDRAWN.search(nearby))

    for when,pos,kind in dates(text,pub):
        if kind not in (1,2,3) or abs((when-pub).days)>1500:
            continue
        end=boundaries.get(pos)
        if end is None and kind==2:
            next_match=[t for s,t in boundaries.items() if pos<s<pos+8]
            end=min(next_match,default=None)
        if end and (when<=cutoff or upcoming(when,pos,end)):
            result.append((str(when),pos,end))
        mention=named.get(pos)
        if announced and end and mention and mention[3] is None and mention[6] is None and (pub-when).days>180:
            try:
                next_year=when.replace(year=when.year+1)
            except ValueError:
                continue
            if upcoming(next_year,pos,end):
                result.append((str(next_year),pos,end))
    for hit in DATEISH.finditer(text):
        try:
            when=date.fromisoformat(hit[0])
        except ValueError:
            continue
        if (when<=cutoff or upcoming(when,hit.start(),hit.end())) and abs((when-pub).days)<=1500:
            result.append((str(when),hit.start(),hit.end()))
    return unique(result)


def load_model():
    from transformers import AutoModelForQuestionAnswering,AutoTokenizer

    MODEL_DIR.mkdir(exist_ok=True,parents=True)
    for name in FILES:
        p=MODEL_DIR/name
        temp=p.with_suffix(p.suffix+".part")
        if not p.exists():
            subprocess.run(["curl","-fLsS","--retry","3","--retry-delay","3","--connect-timeout","20",
                  "--max-time","450","--continue-at","-","-o",str(temp),
                  f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"],check=True)
            temp.replace(p)
    with (MODEL_DIR/"model.safetensors").open("rb") as f:
        assert file_digest(f,"sha256").hexdigest()==MODEL_SHA
    tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True,use_fast=True)
    assert tokenizer.is_fast
    model=AutoModelForQuestionAnswering.from_pretrained(MODEL_DIR,local_files_only=True,attn_implementation="sdpa").eval()
    return model,tokenizer


def score_pairs(rows,span_limit=5,mention_offsets=False):
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model,tok=load_model()
    records={}
    for start in range(0,len(rows),20):
        batch=rows[start:start+20]
        encoded=tok([x[1][:500] for x in batch],[x[2] for x in batch],return_tensors="pt",padding=True,
                   truncation="only_second",max_length=184,return_offsets_mapping=True)
        offsets=encoded.pop("offset_mapping").numpy()
        with torch.inference_mode():
            answer=model(**encoded)
            left=answer.start_logits.numpy()
            right=answer.end_logits.numpy()
        assert np.isfinite(left).all() and np.isfinite(right).all()
        for i,(key,question,doc,mentions) in enumerate(batch):
            tokens=np.array([v==1 for v in encoded.sequence_ids(i)])
            if not tokens.any():
                records[key]=[]
                continue
            independent=float(left[i,tokens].max()+right[i,tokens].max())
            null=float(left[i,0]+right[i,0])
            ranked={}
            for value,lo,hi in mentions:
                mask=tokens&(offsets[i,:,0]<hi)&(offsets[i,:,1]>lo)
                selected=np.flatnonzero(mask)
                if not len(selected) or offsets[i,selected[-1],1]<hi:
                    continue
                a,b=selected[0],selected[-1]
                logit=float(left[i,a]+right[i,b])
                quality=min(logit-independent,.45*(logit-null))
                span=(value,lo,hi) if mention_offsets else value
                if quality>ranked.get(span,-np.inf):
                    ranked[span]=quality
            records[key]=sorted(ranked.items(),key=lambda x:-x[1])[:span_limit]
        if start%400==0:
            print("NTO_SPAN_QA_PAIRS",start+len(batch),len(rows),flush=True)
    return records


def duration(a,b,unit):
    if unit=="days":
        return (b-a).days
    if unit=="weeks":
        return (b-a).days//7
    months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=="months" else months//12


def difference_offers(key,document_ids,found,separate):
    ranked={}
    for depth,p in enumerate(document_ids):
        first,second=(1,2) if separate else (0,0)
        for a,x in found.get((key,first,p),[]):
            for b,y in found.get((key,second,p),[]):
                if a==b:
                    continue
                answer=format(abs(float(a)-float(b)),".9g")
                weight=(x+y)*.5-.10*depth
                if answer not in ranked or weight>ranked[answer][0]:
                    ranked[answer]=(float(weight),[p])
    return sorted(((a,*v) for a,v in ranked.items()),key=lambda x:(-x[1],x[0]))[:12]


def offers(key,document_ids,found,mode,unit,cutoff=None):
    by_value={}
    def add(answer,weight,evidence):
        previous=by_value.get(answer)
        if previous is None or weight>previous[0]:
            by_value[answer]=(float(weight),unique(evidence))
    depths={p:i for i,p in enumerate(document_ids)}
    for p in document_ids:
        for value,s in found.get((key,0,p),[]):
            if cutoff is not None and value>cutoff:
                continue
            add(value,s-.10*depths[p],[p])
    if mode=="interval":
        endpoints=[]
        for side in (1,2):
            available=[]
            for p in document_ids:
                available.extend((date.fromisoformat(a),s-.10*depths[p],p) for a,s in found.get((key,side,p),[]))
            endpoints.append(sorted(available,key=lambda a:-a[1])[:14])
        for a,x,p in endpoints[0]:
            for b,y,q in endpoints[1]:
                if a<b:
                    add(str(duration(a,b,unit)),.57*(x+y)-.38,[p,q])
    return sorted(((a,*v) for a,v in by_value.items()),key=lambda x:(-x[1],x[0]))[:12]


def main(prospective=False,comparison=False,choice_read=False,relaxed=False,status_read=False,background_search=False):
    assert sum((prospective,comparison,choice_read,status_read,background_search))<=1
    assert not relaxed or choice_read
    output=OUT
    if prospective:
        output=OUT.with_name("extractive-prospective-dates")
    if comparison:
        output=OUT.with_name("extractive-comparison-roles")
    if choice_read:
        output=OUT.with_name("extractive-choice-relaxed" if relaxed else "extractive-choice-spans")
    if status_read:
        output=OUT.with_name("extractive-status-spans")
    if background_search:
        output=OUT.with_name("extractive-background")
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    latest=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    sig=json.loads(latest.with_name("metrics.json").read_text())["sha256"]
    assert sha256(latest.read_bytes()).hexdigest()==sig
    learned=json.loads(latest.read_text())
    raw=json.loads((story/"independent-story-ranks.json").read_text())
    corrected={}
    if background_search:
        path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="background-merge")
        blob=path.read_bytes()
        corrected_sha=json.loads(path.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
        assert sha256(blob).hexdigest()==corrected_sha
        corrected=json.loads(blob)
        assert set(corrected)==set(raw)
    status_candidates,status_ranks={},{}
    if status_read:
        src=next(p for p in INPUT.rglob("rankings.json") if p.parent.name=="status-update-adjacent")
        status_metrics=json.loads(src.with_name("metrics.json").read_bytes())
        assert sha256(src.read_bytes()).hexdigest()==status_metrics["rankings_sha256"]
        status_ranks=json.loads(src.read_bytes())
        candidates=src.with_name("candidates.json")
        assert sha256(candidates.read_bytes()).hexdigest()==status_metrics["candidates_sha256"]
        status_candidates=json.loads(candidates.read_bytes())
    for name in ("focus_grounding.py","quantities.py","compact_pointer.py","split_by_ids.py"):
        sys.path.insert(0,str(next(INPUT.rglob(name)).parent))
    sys.path.insert(0,str(data))
    import score
    import submission
    from focus_grounding import quantity_spans,stems
    from quantities import dates,calendar
    from compact_pointer import events
    from split_by_ids import reader_folds
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    assert set(qs.index)==set(base.index)==set(raw)==set(learned)
    groups=read(data/"train_groups.csv").group.loc[train.index]
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    pub={p:date.fromisoformat(str(v)) for p,v in posts.date.items()}
    helpers=(quantity_spans,dates,calendar)
    tasks=[]
    packets={}
    formats=("choice",) if choice_read else ("status",) if status_read else ("date","number")
    for row in qs.itertuples():
        if row.answer_format not in formats:
            continue
        if prospective and row.answer_format!="date":
            continue
        roles=comparison_sides(row.question) if comparison and row.answer_format=="number" else None
        if comparison and not roles:
            continue
        k=row.Index
        cutoff=date.fromisoformat(row.asked_at)
        unit=UNITS.get(row.unit.lower().strip())
        sides=events(row.question)
        mode=("interval" if row.answer_format=="number" and unit and sides[0]!=sides[1] and ELAPSED.search(row.question.lower())
              else row.answer_format)
        if roles:
            mode="difference"
        original=raw[k]["raw"][:8]
        broad=unique(p for pair in zip(raw[k]["expansion"],learned[k]["adapted"]) for p in pair)[:8]
        if background_search:
            original=corrected[k]["raw"][:8]
            broad=corrected[k]["background"][:8]
            assert len(original)==len(broad)==8
        if status_read:
            updates=unique(p for name in ("adjacent_pair","adjacent") for _,_,refs in status_candidates[k][name] for p in refs[:2])
            broad=unique([*updates,*broad,*status_ranks[k]["bridged"]])[:12]
        all_ids=unique([*original,*broad])
        assert all(pub[p]<=cutoff for p in all_ids)
        lookups=[(0,row.question,row.answer_format)]
        options=json.loads(row.options) if choice_read else None
        if roles:
            lookups.extend((i+1,question,"number") for i,question in enumerate(roles))
        elif mode=="interval":
            lookups.extend((i+1,('Когда опубликовали сообщение об этом событии: ' if REPORT.search(r.lower())
                              else 'Когда произошло это событие: ')+r+'?',"date") for i,r in enumerate(sides))
        for side,question,kind in lookups:
            for p in all_ids:
                match_question=row.question if comparison else question
                document=context(posts.at[p,"text"],match_question,pub[p],stems)
                if choice_read:
                    choices=option_spans(document,options,relaxed)
                elif status_read:
                    choices=status_spans(document,pub[p],cutoff,dates)
                else:
                    choices=spans(document,kind,pub[p],cutoff,row.unit,helpers,announced=prospective)
                if comparison:
                    body_start=document.index(". ")+2
                    choices=[span for span in choices if span[1]>=body_start]
                if choices:
                    tasks.append(((k,side,p),question,document,choices))
        packets[k]=dict(raw=original,expanded=broad,mode=mode,unit=unit,cutoff=row.asked_at)
    print("NTO_SPAN_QA_READY",len(packets),len(tasks),flush=True)
    found=score_pairs(tasks,14 if prospective else 5)
    proposals={}
    for k,d in packets.items():
        if comparison:
            proposals[k]={name:difference_offers(k,d[name],found,True) for name in ("raw","expanded")}
            proposals[k]["unsplit"]=difference_offers(k,d["expanded"],found,False)
        else:
            proposals[k]={name:offers(k,d[name],found,d["mode"],d["unit"]) for name in ("raw","expanded")}
        if prospective:
            proposals[k]["past_only"]=offers(k,d["expanded"],found,d["mode"],d["unit"],d["cutoff"])
    payload=json.dumps(proposals,sort_keys=True).encode()
    (output/"candidates.json").write_bytes(payload)
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    best={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    initial={k:score.score_item(item,best[k])["s"] for k,item in gold.items()}
    arms={s:base.copy() for s in ("raw","expanded","merged")}
    if prospective:
        arms["past_only"]=base.copy()
    if comparison:
        arms["unsplit"]=base.copy()
    grid=[(floor,lead) for floor in (-1.4,-.9,-.6,-.3,-.12) for lead in (.15,.45,.85)]

    def pick(k,profile,threshold):
        if not profile:
            return None
        answer,weight,ev=profile[0]
        if threshold and status_read and (best[k]["answer"]!="promised" or answer=="promised"):
            return None
        if threshold and (weight<threshold[0] or len(profile)>1 and weight-profile[1][1]<threshold[1]):
            return None
        return dict(answer=answer,evidence=unique([*ev,*best[k]["evidence"]])[:5])

    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    selected=[]
    for fit,held in folds:
        idx=train.index[fit].intersection(list(proposals))
        choices=[]
        for _,valid in GroupKFold(3).split(idx,groups=groups.loc[idx]):
            gains=Counter()
            for k in idx[valid]:
                for arg in grid:
                    guess=pick(k,proposals[k]["expanded" if status_read else "raw"],arg)
                    if guess:
                        change=score.score_item(gold[k],guess)["s"]-initial[k]
                        gains[arg]+=gold[k]["_w"]*change
            choices.append(gains)
        allowed=[x for x in grid if min(c[x] for c in choices)>=0 and sum(c[x]>0 for c in choices)>=2]
        gate=max(allowed,key=lambda x:sum(c[x] for c in choices)) if allowed else None
        selected.append(gate)
        for k in qs.index[held].intersection(list(proposals)):
            for name in arms:
                if name=="merged" and gate is None:
                    continue
                pred=pick(k,proposals[k][name if name!="merged" else "expanded"],gate if name=="merged" else None)
                if pred:
                    arms[name].loc[k]=pred["answer"]," ".join(map(str,pred["evidence"]))
    bounds=defaultdict(lambda:np.zeros(5))
    for k,item in gold.items():
        if k not in proposals:
            continue
        for arm,values in proposals[k].items():
            options=[score.score_item(item,dict(answer=a,evidence=unique([*refs,*best[k]["evidence"]])[:5])) for a,_,refs in values]
            correct=any(x["a"]>0 for x in options)
            upper=max([initial[k],*[x["s"] for x in options]])
            keys=["questions" if choice_read or status_read else "numeric",packets[k]["mode"],f"{item['level']}/{packets[k]['mode']}"]
            if prospective and item["answer"] not in score.SPECIAL and item["answer"]>train.at[k,"asked_at"]:
                keys.append("future_date")
            for key in keys:
                bounds[key,arm]+=item["_w"]*np.array([1.,bool(options),correct,initial[k],upper])
    report={"selected":selected,"retrieval_sha256":sig,"candidates_sha256":sha256(payload).hexdigest(),
            "baseline":score.total([score.score_item(gold[k],best[k]) for k in train.index]),"scope":{},"arms":{}}
    if background_search:
        report["corrected_sha256"]=corrected_sha
        report["retrieval_changes"]={part:sum(packets[k]["raw"]!=packets[k]["expanded"] for k in subset.index if k in packets)
                                     for part,subset in (("train",train),("test",test))}
    for (key,arm),(weight,n,c,b,o) in bounds.items():
        report["scope"].setdefault(key,{})[arm]=dict(proposed=100*n/weight,hit=100*c/weight,base=100*b/weight,oracle=100*o/weight)
    for name,frame in arms.items():
        result={"S":score.total([score.score_item(gold[k],dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split())) for k in train.index]),"files":{}}
        for part,subset in (("train",train),("test",test)):
            out=frame.loc[subset.index]
            assert all(pub[int(p)]<=date.fromisoformat(subset.at[k,"asked_at"]) for k,r in out.iterrows() for p in r.evidence.split())
            path=output/f"{name}-{part}.csv"
            out.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                           submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            result["files"][part]=dict(changes=int(out.ne(base.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        report["arms"][name]=result
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_SPAN_QA_RESULT",{a:v["S"] for a,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    main()
