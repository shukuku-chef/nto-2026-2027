"""Rank calendar calculations with both publication excerpts in the reader input."""

from collections import Counter, defaultdict
from datetime import date
from hashlib import file_digest, sha256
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
from transformers import AutoModel, AutoTokenizer, __version__ as transformers_version

from calendar_pair_rank import ELAPSED, UNIT, labels, pairs, predict, terms, train_ranker
from train_proof_reader import MODEL, RELEASE, acquire, read


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-pair-context")
SEED = 2643
BUDGET = 60
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


def input_bank(folder):
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name==folder)
    raw = path.read_bytes()
    expected = json.loads(path.with_name("metrics.json").read_bytes())["sha256"]
    assert sha256(raw).hexdigest()==(expected["ranks"] if isinstance(expected,dict) else expected)
    return json.loads(raw), sha256(raw).hexdigest()


def shortlist(packet, priority=()):
    if packet is None:
        return None
    x,value,proof,_,docs = packet
    # The tail of the feature row starts with start/end lexical support.
    lexical = .38*(x[:,34]+x[:,35]) + .24*x[:,36]
    order = [*priority,*np.argsort(-lexical,kind="stable")]
    per_value = Counter()
    per_proof = Counter()
    used = set()
    kept = []
    for i in order:
        a = int(value[i])
        refs = proof[i]
        key = a,refs
        if key in used or per_value[a]>=4 or per_proof[refs]>=7:
            continue
        used.add(key)
        per_value[a]+=1
        per_proof[refs]+=1
        kept.append(i)
        if len(kept)==BUDGET:
            break
    v = value[kept]
    counts = Counter(map(int,v))
    adjustment = np.log(np.array([counts[int(a)] for a in v],dtype=np.float32))
    return x[kept],v,[proof[i] for i in kept],adjustment,docs


def crop(text, query):
    lines = [s.strip() for s in SENTENCES.split(text) if s.strip()][:40]
    if not lines:
        return ""
    best = max(lines,key=lambda s:len(terms(s)&query)/(1+len(s)/240))
    return best[:130]


def pair_key(refs,features):
    # Feature 39 identifies a question-date endpoint in a one-source calculation.
    return refs, bool(features[39])


def encode(texts, tokenizer):
    model = AutoModel.from_pretrained(MODEL,local_files_only=True,add_pooling_layer=False).eval()
    # Fix the projection before reading labels or validation metrics.
    rng = np.random.default_rng(SEED)
    projection = rng.normal(0,1/np.sqrt(model.config.hidden_size),(model.config.hidden_size,32)).astype(np.float32)
    result = []
    for start in range(0,len(texts),48):
        questions, evidence = zip(*texts[start:start+48],strict=True)
        batch = tokenizer(list(questions),list(evidence),max_length=174,truncation=True,padding=True,return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**batch).last_hidden_state[:,0].numpy()
        result.append(outputs@projection)
    return np.concatenate(result)


def calibrate(ids, data, targets, weights, groups, gold, baseline, score, fold, validation=None):
    validation = data if validation is None else validation
    rules = [(a,b) for a in (.06,.12,.21,.33,.48) for b in (.05,.12,.24)]
    performance = []
    for inner,valid in GroupKFold(2).split(ids,groups=groups.loc[ids]):
        model = train_ranker(ids[inner],data,targets,weights,SEED+fold)
        gains = Counter()
        for k in ids[valid].intersection(validation):
            output = predict(model,validation[k],baseline[k]["answer"])
            if not output:
                continue
            guess,lead,delta = output
            change = gold[k]["_w"]*(score.score_item(gold[k],guess)["s"]-score.score_item(gold[k],baseline[k])["s"])
            for rule in rules:
                if lead>=rule[0] and delta>=rule[1]:
                    gains[rule]+=change
        performance.append(gains)
    safe = [rule for rule in rules if min(g[rule] for g in performance)>0]
    return max(safe,key=lambda r:sum(g[r] for g in performance)) if safe else None


def run(with_teacher=False):
    out_dir = OUT.with_name("calendar-pair-context-teacher") if with_teacher else OUT
    out_dir.mkdir(exist_ok=True,parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    for module in ("quantities.py","compact_pointer.py","split_by_ids.py"):
        sys.path.insert(0,str(next(INPUT.rglob(module)).parent))
    sys.path.insert(0,str(data))
    from quantities import dates as date_mentions
    from compact_pointer import events
    from split_by_ids import reader_folds
    import score
    import submission

    train,test = [read(data/f"{part}.csv") for part in ("train","test")]
    questions = pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups = read(data/"train_groups.csv").group.loc[train.index]
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    weight = {k:np.sqrt(v["_w"]) for k,v in gold.items()}
    baseline = pd.concat([read(story/f"pool-followup{suffix}.csv") for suffix in ("-oof","")])
    original = {k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in baseline.iterrows()}
    raw, raw_sha = input_bank("contrastive-retrieval")
    fresh, fresh_sha = input_bank("trained-background-merge")
    posts = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates = {p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    texts = []
    selected = {}
    full = {}
    evidence_keys = {}
    for row in questions.itertuples():
        if row.answer_format!="number" or row.unit.lower().strip() not in UNIT or not ELAPSED.search(row.question.lower()):
            continue
        k = row.Index
        sides = [terms(v) for v in events(row.question)]
        selected[k] = {}
        full[k] = {}
        positions = {}
        raw_docs = raw[k]["dense"][:24]
        modes = [("raw",raw_docs),("search",fresh[k]["background"][:24])]
        if with_teacher and k in gold:
            verified = gold[k]["_G"]
            docs = list(dict.fromkeys([*raw_docs[:14],*verified,*raw_docs[14:]]))[:30]
            modes.append(("teacher",docs))
        for arm, docs in modes:
            full[k][arm] = pairs(row,docs,posts,dates,(date_mentions,events))
            priority = []
            if arm=="teacher" and (target:=labels(full[k][arm],gold[k],score)) is not None:
                ranked = np.argsort(-target,kind="stable")
                priority = [i for i in ranked if target[i]>0][:12]
            packet = shortlist(full[k][arm],priority)
            if packet is None:
                continue
            selected[k][arm] = packet
            for refs,features in zip(packet[2],packet[0],strict=True):
                identity = pair_key(refs,features)
                if identity in positions:
                    continue
                sections = [f"Источник о начале, {dates[refs[0]]}. {crop(posts.at[refs[0],'text'],sides[0])}"]
                if len(refs)==2:
                    sections.append(f"Источник о конце, {dates[refs[1]]}. {crop(posts.at[refs[1],'text'],sides[1])}")
                elif identity[1]:
                    sections.append(f"Дата вопроса. {row.asked_at}.")
                else:
                    sections.append(f"Конец в той же публикации. {crop(posts.at[refs[0],'text'],sides[1])}")
                positions[identity] = len(texts)
                texts.append((row.question[:280]," ".join(sections)))
        evidence_keys[k] = positions
    print("NTO_PAIR_CONTEXT_READY",len(selected),len(texts),flush=True)
    acquire()
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    hidden = encode(texts,tokenizer)
    print("NTO_PAIR_CONTEXT_ENCODED",hidden.shape,flush=True)

    feature_pools = {(mode,arm):{} for mode in ("lexical","text") for arm in ("raw","search")}
    text_teacher = {}
    for k,banks in selected.items():
        for arm,state in banks.items():
            x,values,cites,dup,ids = state
            contexts = hidden[[evidence_keys[k][pair_key(refs,features)] for refs,features in zip(cites,x,strict=True)]]
            contexts = contexts-contexts.mean(axis=0)
            assembled = np.column_stack((x,contexts)),values,cites,dup,ids
            if arm=="teacher":
                text_teacher[k] = assembled
            else:
                feature_pools["lexical",arm][k] = state
                feature_pools["text",arm][k] = assembled

    targets = {k:y for k,packet in feature_pools["lexical","raw"].items()
               if k in gold and (y:=labels(packet,gold[k],score)) is not None}
    teacher_targets = {k:y for k,packet in text_teacher.items() if (y:=labels(packet,gold[k],score)) is not None}
    folds = reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    predictions = {f"{m}_{p}":baseline.copy() for m,p in feature_pools}
    predictions["text_guarded"] = baseline.copy()
    if with_teacher:
        predictions.update({f"teacher_{arm}":baseline.copy() for arm in ("raw","search","guarded")})
    rules = []
    teacher_rules = []
    collected = {}
    for fold,(fit,held) in enumerate(folds):
        fit_keys = train.index[fit]
        prediction_keys = questions.index[held]
        text_training = feature_pools["text","raw"]
        rule = calibrate(fit_keys,text_training,targets,weight,groups,gold,original,score,fold)
        rules.append(rule)
        teacher_rule = None
        if with_teacher:
            teacher_rule = calibrate(fit_keys,text_teacher,teacher_targets,weight,groups,gold,original,score,fold,
                                     validation=text_training)
        teacher_rules.append(teacher_rule)
        for mode in ("lexical","text","teacher") if with_teacher else ("lexical","text"):
            training = text_teacher if mode=="teacher" else feature_pools[mode,"raw"]
            expected = teacher_targets if mode=="teacher" else targets
            model = train_ranker(fit_keys,training,expected,weight,SEED+100+fold)
            cutoff = teacher_rule if mode=="teacher" else rule
            for arm in ("raw","search"):
                bank = feature_pools["text" if mode=="teacher" else mode,arm]
                for k in prediction_keys.intersection(bank):
                    offers = collected.setdefault(k,[]) if (mode,arm)==("teacher" if with_teacher else "text","search") else None
                    guess,lead,delta = predict(model,bank[k],original[k]["answer"],offers)
                    result = guess["answer"]," ".join(map(str,guess["evidence"]))
                    predictions[f"{mode}_{arm}"].loc[k] = result
                    if mode!="lexical" and arm=="search" and cutoff and lead>=cutoff[0] and delta>=cutoff[1]:
                        predictions[f"{mode}_guarded"].loc[k] = result
        print("NTO_PAIR_CONTEXT_FOLD",fold,rule,teacher_rule,flush=True)

    def evaluate(frame):
        return {k:score.score_item(item,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,item in gold.items()}
    old = evaluate(baseline)
    reference = {name:evaluate(f) for name,f in predictions.items()}
    inputs = {arm:{"before":sum(k in gold and labels(v[arm],gold[k],score) is not None for k,v in full.items()),
                   "shortlist":sum(k in gold and labels(v.get(arm),gold[k],score) is not None for k,v in selected.items())}
              for arm in ("raw","search")}
    report = dict(base=score.total(old.values()),seed=SEED,release=RELEASE,rules=rules,arms={},coverage=inputs,
                  raw_sha256=raw_sha,search_sha256=fresh_sha,
                  versions={"torch":torch.__version__,"transformers":transformers_version,"numpy":np.__version__})
    if with_teacher:
        report["teacher_rules"] = teacher_rules
        report["teacher_questions"] = len(teacher_targets)
    for mode,frame in predictions.items():
        files = {}
        for part,rows in (("train",train),("test",test)):
            path = out_dir/f"{mode}-{part}.csv"
            out = frame.loc[rows.index]
            out.to_csv(path)
            assert all(dates[int(p)]<=date.fromisoformat(rows.at[k,"asked_at"]) for k,r in out.evidence.items() for p in r.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part] = dict(changes=int(out.ne(baseline.loc[out.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        values = reference[mode]
        compare = reference[mode.replace("text","lexical")] if mode in ("text_raw","text_search") else old
        if mode in ("teacher_raw","teacher_search"):
            compare = reference[mode.replace("teacher","text")]
        by = defaultdict(lambda:np.zeros(2))
        for k,r in old.items():
            by[groups[k]]+=r["w"]*np.array([values[k]["s"]-compare[k]["s"],1.])
        matrix = np.array(list(by.values()))
        boot = matrix[np.random.default_rng(SEED).integers(len(matrix),size=(1200,len(matrix)))].sum(1)
        report["arms"][mode]=dict(S=score.total(values.values()),files=files,
                                  CI=np.quantile(100*boot[:,0]/boot[:,1],[.025,.975]).tolist(),
                                  reference="text" if mode in ("teacher_raw","teacher_search")
                                  else "lexical" if compare is not old else "archive")
    blob = json.dumps(collected,sort_keys=True).encode()
    (out_dir/"candidates.json").write_bytes(blob)
    report["candidate_sha256"] = sha256(blob).hexdigest()
    (out_dir/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_PAIR_CONTEXT_RESULT",{name:v["S"] for name,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        run()
