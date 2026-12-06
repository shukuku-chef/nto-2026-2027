"""Learn which short passages make a dated publication useful as evidence."""
from collections import Counter
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from nto_independent_numeric import CONTENT, DATA, ASSETS, grade, read, reader_folds, score, submission


OUT = CONTENT / "span-evidence"
WORD = re.compile(r"[а-яa-z0-9]+")
BREAK = re.compile(r"(?<=[.!?])\s+|\n+|\s+[•▪]\s+")
ROLE = re.compile(r"\s(?:между|с момента|со дня|от момента|до|после)\s")
CUE = [re.compile(p) for p in (
    r"\d|полтор|двух|трех|четырех|пяти|тысяч|миллион",
    r"впервые|сообщ|опублик|написа|анонс",
    r"откры|состоя|запусти|закончи|заверши|начал|произош",
    r"обещ|план|предстои|намече|ожида|должн|буде[тм]",
    r"отло[жч]|перен[ео]с|отмен|отказ|не будет|не состоя",
    r"уже|теперь|пока|по-прежнему|до сих пор|вновь|снова",
)]
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба обаих году года день дни дней месяц месяцев лет время после перед".split())
FORMATS = ("number", "date", "status", "yesno", "choice")


def tokenize(text):
    return [w[:6] for w in WORD.findall(text.lower().replace("ё", "е"))
            if (len(w) >= 3 or w.isdecimal()) and w not in STOP]


def ordered_coverage(anchors, words):
    """Share of adjacent anchor pairs in the same order within a short span."""
    if len(anchors) < 2:
        return 0.
    seen = set()
    for i, word in enumerate(words):
        seen.update((word, right) for right in words[i+1:i+9])
    return sum(pair in seen for pair in zip(anchors, anchors[1:])) / (len(anchors)-1)


def windows(text):
    pieces = []
    for sent in BREAK.split(text):
        use = sent.strip()
        if not use:
            continue
        pieces.extend(use[i:i+480] for i in range(0, len(use), 400))
    if not pieces:
        return [""]
    return pieces + [f"{a} {b}" for a, b in zip(pieces, pieces[1:]) if len(a)+len(b)<560]


def make_spans(row, doc_ids, raw, age, cache):
    text = row.question.lower().replace("ё", "е")
    words = tokenize(text)
    query = set(words)
    first, *second = ROLE.split(text, maxsplit=1)
    left = set(tokenize(first))
    right = set(tokenize(second[0])) if second else set()
    unit = set(tokenize(row.unit))
    opt = [set(tokenize(re.sub(r"^[a-d][)]\s*", "", s, flags=re.I))) for s in json.loads(row.options)] if row.answer_format == "choice" else []
    distinctive = [s - set.union(set(), *(o for k, o in enumerate(opt) if k != j)) for j, s in enumerate(opt)]
    rarity = Counter()
    for doc in raw:
        rarity.update(cache[doc][0] & query)
    idf = {k:np.log((len(raw)+2)/(rarity[k]+1)) for k in query}
    denom = max(.01, sum(idf.values()))
    rare = sorted(words, key=lambda x:-idf[x])[:5]
    rare = [w for w in words if w in rare]
    rank = {doc:j for j, doc in enumerate(raw)}

    def share(a, b):
        return len(a&b)/max(1,len(a))

    def build(doc):
        doc_tokens, pieces = cache[doc]
        doc_match = share(query, doc_tokens)
        features, local = [], []
        for i, (span, tokens, terms) in enumerate(pieces):
            anchor = sum(idf[k] for k in query&terms)/denom
            lex = share(query, terms)
            order = ordered_coverage(rare,[w for w in tokens if w in query])
            option = sorted((share(s,terms) for s in distinctive),reverse=True)
            best, next_best = (option+[0.,0.])[:2]
            features.append([anchor,lex,order,share(left,terms),share(right,terms),
                             share(unit,terms),best,best-next_best,doc_match,
                             1/(1+rank[doc]) if doc in rank else 0.,
                             np.log1p(age[doc]),np.log1p(len(tokens)),i==0,
                             *[bool(p.search(span)) for p in CUE],
                             *[bool(p.search(text)) for p in CUE],
                             *[row.answer_format==label for label in FORMATS]])
            local.append(.7*anchor+.16*lex+.1*order+.04*best)
        keep = np.argsort(-np.array(local),kind="stable")[:5]
        return np.asarray(features,dtype=np.float32)[keep],np.asarray(local)[keep]

    return {doc:build(doc) for doc in doc_ids}


def fit_model(packets, items, ids):
    bags = [(x,local,doc in refs,weight) for qid in ids
            if (item:=items[qid])["_G"] and qid in packets
            for refs,weight in [(set(item["_G"]),np.sqrt(item["_w"])/len(packets[qid]))]
            for doc,(x,local) in packets[qid].items()]
    ranks = np.concatenate([local for _,local,_,_ in bags])
    values = np.vstack([x for x,_,_,_ in bags])
    boundaries = np.r_[0,np.cumsum([len(x) for x,_,_,_ in bags])]
    model = None
    for step in range(2):
        xs, ys, weights = [], [], []
        for i,(x,local,good,w) in enumerate(bags):
            scores = ranks[boundaries[i]:boundaries[i+1]]
            best = np.argsort(-scores,kind="stable")[:1 if good else 2]
            xs.append(x[best])
            ys.extend([good]*len(best))
            weights.extend([w*(3. if good else 1.)/len(best)]*len(best))
        model = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
                    learning_rate=.055,l2_regularization=2.,random_state=42).fit(
                    np.vstack(xs),ys,sample_weight=np.asarray(weights)*100)
        if step==0:
            ranks = model.predict_proba(values)[:,1]+.2*ranks
    return model


def proposal(packet, model, prior):
    docs = list(packet)
    values = np.vstack([x for x,_ in packet.values()])
    edges = np.r_[0,np.cumsum([len(x) for x,_ in packet.values()])]
    all_p = model.predict_proba(values)[:,1]
    ranked = {p:float(np.max(all_p[edges[i]:edges[i+1]])) for i,p in enumerate(docs)}
    best = sorted(ranked,key=lambda p:-ranked[p])[:5]
    index = {p:i for i,p in enumerate(prior)}
    mix = sorted(ranked,key=lambda p:-(ranked[p]+.22/(1+index[p]) if p in index else ranked[p]))[:5]
    old_scores = [ranked.get(p,0.) for p in prior]
    margin = ranked[best[0]]-max(old_scores,default=0.)
    policies = {"rerank":best,"mix":mix,"replace_last":list(dict.fromkeys([*prior[:3],*best]))[:5]}
    return policies,margin


def run():
    OUT.mkdir(exist_ok=True)
    archive_path = CONTENT/"pool-followup-results"
    train,test = [read(DATA/f"{part}.csv") for part in ("train","test")]
    qs = pd.concat([train,test]).drop(columns=["level","answer","evidence"])
    archive = pd.concat([read(archive_path/f"pool-followup{s}.csv") for s in ("-oof","")])
    groups = read(DATA/"train_groups.csv").group.loc[train.index]
    ranks = json.loads((CONTENT/"independent-retrieval/ranks.json").read_text())
    assert set(ranks)==set(qs.index)==set(archive.index)
    posts = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates = pd.to_datetime(posts.date).to_dict()
    raw,wider = {},{}
    priors = {k:list(map(int,v.split())) for k,v in archive.evidence.items()}
    ids = {p for k,r in ranks.items() for p in [*r["raw"][:30],*r["expansion"][:34],*priors[k]]}
    cache = {}
    for doc in sorted(ids):
        txt=posts.at[doc,"text"].lower().replace("ё","е")
        pieces = [(part,tokens,set(tokens)) for part in windows(txt) if (tokens:=tokenize(part))]
        cache[doc] = (set(tokenize(txt)),pieces or [("",[],set())])
    for row in qs.itertuples():
        qid = row.Index
        raw_ids = ranks[qid]["raw"][:30]
        wider_ids = list(dict.fromkeys([*raw_ids,*ranks[qid]["expansion"][:34],*priors[qid]]))
        if not raw_ids:
            continue
        age = {p:(pd.Timestamp(row.asked_at)-dates[p]).days for p in wider_ids}
        assert min(age.values())>=0
        raw[qid] = make_spans(row,raw_ids,raw_ids,age,cache)
        additions = [p for p in wider_ids if p not in raw[qid]]
        wider[qid] = {**raw[qid],**make_spans(row,additions,raw_ids,age,cache)}
    print("NTO_SPAN_PACKETS",len(raw),len(cache),flush=True)

    gold = {g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    folds = reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    rules = [(name,cutoff) for name in ("rerank","mix","replace_last") for cutoff in (-1.,.04,.12,.24)]
    eligible = {k for k in raw if archive.at[k,"answer"] not in ("skip","no_info")}
    variants = {s:archive.copy() for s in ("guarded","rerank","mix")}
    details = []
    for fold,(fit,held) in enumerate(folds):
        ids = train.index[fit]
        measured = []
        for a,b in GroupKFold(2).split(ids,groups=groups.loc[ids]):
            model = fit_model(raw,gold,ids[a])
            delta = Counter()
            for k in ids[b].intersection(list(eligible)):
                # Calibrate with only label-independent retrieval on the inner split.
                pool = {**raw[k],**{p:wider[k][p] for p in priors[k]}}
                options,margin = proposal(pool,model,priors[k])
                orig = grade(gold[k],archive.loc[k])["s"]
                for name,cutoff in rules:
                    if margin>=cutoff:
                        change = score.score_item(gold[k],dict(answer=archive.at[k,"answer"],evidence=options[name]))["s"]-orig
                        delta[name,cutoff]+=gold[k]["_w"]*change
            measured.append(delta)
        allowed = [r for r in rules if min(sums[r] for sums in measured)>0]
        picked = max(allowed,key=lambda r:sum(sums[r] for sums in measured)) if allowed else None
        model = fit_model(raw,gold,ids)
        for k in qs.index[held]:
            if k not in eligible:
                continue
            options,margin = proposal(wider[k],model,priors[k])
            for name in ("rerank","mix"):
                variants[name].at[k,"evidence"] = " ".join(map(str,options[name]))
            if picked and margin>=picked[1]:
                variants["guarded"].at[k,"evidence"] = " ".join(map(str,options[picked[0]]))
        details.append(dict(fold=fold,rule=picked))
        print("NTO_SPAN_FOLD",fold,picked,flush=True)

    report = {"selection":details,"baseline":score.total([grade(gold[k],archive.loc[k]) for k in train.index])}
    for name,pred in variants.items():
        rows = [grade(gold[k],pred.loc[k]) for k in train.index]
        result = {"S":score.total(rows),"level":score.summarize(rows)["level"]}
        for part,frame in (("train",train),("test",test)):
            chunk = pred.loc[frame.index]
            p = OUT/f"{name}-{part}.csv"
            chunk.to_csv(p)
            if part=="test":
                assert chunk.index.equals(read(DATA/"sample_submission.csv").index)
            assert all(dates[int(doc)]<=pd.Timestamp(frame.at[k,"asked_at"]) for k,r in chunk.iterrows() for doc in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                        submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            result[part] = dict(changes=int(chunk.evidence.ne(archive.loc[frame.index,"evidence"]).sum()),sha256=sha256(p.read_bytes()).hexdigest())
        report[name]=result
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_SPAN_S",report["guarded"]["S"],flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
