"""Compare pointwise and listwise learning on identical numeric answer proposals."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from calibrated_utility import both, confidence_features, match, program_inputs, read, response


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/listwise-numeric-selection")
SEED = 2851
FORMATS = ("number", "date", "yesno", "status", "choice")
ACTIVE = ("number", "date")
MARGINS = (.035, .075, .13, .22, .36)
POLICIES = ("all", "answer", "skip")
MODELS = ("pointwise","listwise")
DURATION = re.compile(r"прош|отдел|между|срок|спустя|интервал|с момента|со дня|с даты|от.+до",re.I)
TIME_UNIT = re.compile(r"^\s*(?:полн\w*\s+)?(?:д(?:ень|н|а|ей)|недел|месяц|лет|год|суток)",re.I)
ARITHMETIC = re.compile(r"разниц|насколько|на сколько|во сколько|сколько раз|процент|сумм|вместе|средн|всего",re.I)


def load_calendar(name):
    path = next(p for p in INPUT.rglob("candidates.json") if p.parent.name==name)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest==json.loads(path.with_name("metrics.json").read_bytes())["candidate_sha256"]
    return {k:[(str(a),list(map(int,refs))) for a,_,refs in options[:16]]
            for k,options in json.loads(raw).items()}, digest


def align(qids, packets, rewards):
    max_candidates = max(len(packets[k][0]) for k in qids)
    width = packets[qids[0]][1].shape[1]
    features = np.zeros((len(qids), max_candidates, width), dtype=np.float32)
    scores = np.zeros((len(qids), max_candidates), dtype=np.float32)
    present = np.zeros(scores.shape, dtype=bool)
    for i,k in enumerate(qids):
        part = packets[k][1]
        n = len(part)
        features[i,:n] = part
        present[i,:n] = True
        if rewards is not None:
            scores[i,:n] = rewards[k]
    return features, scores, present


def paired_features(challengers, incumbents):
    return np.concatenate((challengers,incumbents,challengers-incumbents),axis=1)


def train_deltas(raw, target, present, contribution, seed):
    row,option=np.nonzero(present)
    alternatives=option!=0
    row,option=row[alternatives],option[alternatives]
    proposed=raw[row,option]
    original=raw[row,0]
    delta=target[row,option]-target[row,0]
    weights=contribution[row]/np.maximum(present.sum(axis=1)[row]-1,1)
    comparisons=np.concatenate((paired_features(proposed,original),paired_features(original,proposed)))
    scores=np.concatenate((delta,-delta))
    model=HistGradientBoostingRegressor(max_iter=130,max_depth=3,max_leaf_nodes=15,min_samples_leaf=22,
                                        learning_rate=.055,l2_regularization=2.5,random_state=seed)
    model.fit(comparisons,scores,sample_weight=np.tile(weights,2))
    return model,None,None


def train(qids, packets, rewards, weights, mode, seed):
    raw, target, present = align(qids, packets, rewards)
    contribution=np.array([np.sqrt(weights[k]) for k in qids],dtype=np.float32)
    if mode=="anchor_delta":
        return train_deltas(raw,target,present,contribution,seed)
    means = raw[present].mean(axis=0)
    scales = raw[present].std(axis=0).clip(.05)
    x = torch.from_numpy(((raw-means)/scales).clip(-7,7))
    y = torch.from_numpy(target)
    mask = torch.from_numpy(present)
    contribution = torch.from_numpy(contribution)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[-1],26),nn.Tanh(),nn.Dropout(.10),nn.Linear(26,1))
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.09)
    for _ in range(22):
        order = rng.permutation(len(qids))
        for start in range(0,len(order),48):
            idx = order[start:start+48]
            values = model(x[idx]).squeeze(-1)
            goal = y[idx]
            here = mask[idx]
            if mode=="pointwise":
                loss = F.smooth_l1_loss(values,goal,beta=.30,reduction="none")
                loss = (loss*here).sum(1)/here.sum(1)
            else:
                log_probs = values.masked_fill(~here,-100).log_softmax(dim=1)
                target_probs = (7*goal).masked_fill(~here,-100).softmax(dim=1)
                cross_entropy = -(target_probs*log_probs).sum(1)
                reward = (log_probs.exp()*goal).sum(1)
                loss = cross_entropy-.55*reward
            opt.zero_grad(set_to_none=True)
            (loss*contribution[idx]).mean().backward()
            opt.step()
    return model.eval(), means, scales


def estimate(qids, packets, fitted, mode):
    model, means, scales = fitted
    x, _, present = align(qids, packets, None)
    if mode=="anchor_delta":
        row,option=np.nonzero(present)
        proposed,original=x[row,option],x[row,0]
        forward=model.predict(paired_features(proposed,original))
        reverse=model.predict(paired_features(original,proposed))
        scores=np.full(present.shape,-np.inf)
        scores[row,option]=(forward-reverse)/2
        assert np.all(scores[:,0]==0)
        return {k:scores[i,:len(packets[k][0])] for i,k in enumerate(qids)}
    with torch.inference_mode():
        values = model(torch.from_numpy(((x-means)/scales).clip(-7,7))).squeeze(-1)
        if mode=="listwise":
            values = values.masked_fill(~torch.from_numpy(present),-100).softmax(dim=1)
        scores = values.numpy()
    return {k:scores[i,:len(packets[k][0])] for i,k in enumerate(qids)}


def picked(estimate):
    j = int(np.argmax(estimate))
    return j, float(estimate[j]-estimate[0])


def operation(row):
    if row.answer_format=="date":
        return "date"
    if TIME_UNIT.search(row.unit) and DURATION.search(row.question):
        return "duration"
    return "arithmetic" if ARITHMETIC.search(row.question) else "literal"


def agreed(packet, estimates, fmt, score):
    a, left = picked(estimates["pointwise"])
    b, right = picked(estimates["listwise"])
    if not a or not b:
        return 0,0.
    left_option,right_option = packet[a],packet[b]
    x,u = score.norm(left_option["answer"],fmt)
    y,v = score.norm(right_option["answer"],fmt)
    if not u or not v or x!=y:
        return 0,0.
    if x not in ("skip","no_info") and not set(left_option["evidence"]).intersection(right_option["evidence"]):
        return 0,0.
    return b,min(left,right)


def choose_rules(ids, packets, rewards, groups, weights, formats, operations, score, fold, do_route, models):
    notes = []
    for inner,(fit,check) in enumerate(GroupKFold(3).split(ids,groups=groups.loc[ids])):
        fit_keys = [k for k in ids[fit] if formats[k] in ACTIVE]
        check_keys = [k for k in ids[check] if formats[k] in ACTIVE]
        estimates = {}
        for mode in models:
            model = train(fit_keys,packets,rewards,weights,mode,SEED+20*fold+inner)
            estimates[mode] = estimate(check_keys,packets,model,mode)
        gain = Counter()
        affected = defaultdict(set)
        for k in check_keys:
            options = packets[k][0]
            choices = {mode:picked(estimates[mode][k]) for mode in models}
            if do_route:
                choices["agreement"] = agreed(options,{m:s[k] for m,s in estimates.items()},formats[k],score)
            for mode,(j,diff) in choices.items():
                if j==0:
                    continue
                answer = options[j]["answer"]
                old_action = "skip" if answer=="skip" else "answer"
                action = "evidence" if answer==options[0]["answer"] else old_action
                delta = weights[k]*(rewards[k][j]-rewards[k][0])
                for threshold in MARGINS:
                    if diff>=threshold:
                        for label in ("all",old_action):
                            gain[mode,None,label,threshold] += delta
                        if do_route:
                            for label in ("all",action):
                                key = mode,operations[k],label,threshold
                                gain[key] += delta
                                affected[key].add(groups[k])
        notes.append((gain,affected))
    policies = {}
    for mode in (*models,"agreement") if do_route else models:
        for group in (None,*sorted(set(operations.values()))) if do_route else (None,):
            options = (*POLICIES,"evidence") if group else POLICIES
            candidates = [(mode,group,kind,t) for kind in options for t in MARGINS]
            allowed = [key for key in candidates if all(n[key]>=0 for n,_ in notes)
                       and sum(n[key]>0 for n,_ in notes)>=2
                       and (group is None or sum(len(a[key]) for _,a in notes)>=4)]
            if allowed:
                winner = max(allowed,key=lambda p:sum(n[p] for n,_ in notes))
                policies[mode,group] = winner[2:]
    return policies


def run(do_route=False,use_delta=False):
    output = OUTPUT.with_name("routed-numeric-selection") if do_route else OUTPUT
    models=(*MODELS,"anchor_delta") if use_delta else MODELS
    if use_delta:
        output=OUTPUT.with_name("anchor-delta-selection")
    output.mkdir(exist_ok=True,parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    archive = next(INPUT.rglob("factorized-input.json")).parent / "alternatives"
    sys.path[:0] = [str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds

    train_frame,test_frame = [read(data/f"{part}.csv") for part in ("train","test")]
    questions = pd.concat([train_frame,test_frame]).drop(columns=["answer","evidence","level"])
    groups = read(data/"train_groups.csv").group.loc[train_frame.index]
    formats = questions.answer_format.to_dict()
    operations = {row.Index:operation(row) for row in questions.itertuples() if row.answer_format in ACTIVE}
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    weights = {k:v["_w"] for k,v in gold.items()}
    base = both(story,"pool-followup").loc[questions.index]
    names = sorted(p.name.removesuffix("-oof.csv") for p in archive.glob("*-oof.csv")
                   if (archive/(p.name.removesuffix("-oof.csv")+".csv")).exists())
    archives = [both(archive,n).reindex(questions.index).fillna("") for n in names]
    assert len(archives)>=8
    programs = program_inputs()
    hashes = {}
    for name in ("calendar-background","calendar-trained-background"):
        selections,digest = load_calendar(name)
        programs.append(selections)
        hashes[name] = digest
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="trained-background-merge")
    content = path.read_bytes()
    hashes["retrieval"] = sha256(content).hexdigest()
    assert hashes["retrieval"]==json.loads(path.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
    retrieval = json.loads(content)
    posts = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"])
    dates = {p:pd.Timestamp(d) for p,d in zip(posts.post_id,posts.date,strict=True)}
    dates.update({v:pd.Timestamp(v) for v in set(questions.asked_at)})

    packets = {}
    rewards = {}
    for row in questions.itertuples():
        k = row.Index
        if row.answer_format not in ACTIVE:
            continue
        incumbent = response(base.at[k,"answer"],base.at[k,"evidence"].split())
        def dated(refs):
            return [int(p) for p in refs if dates[int(p)]<=dates[row.asked_at]]
        old_choices = []
        for i in archives:
            label = i.at[k,"answer"]
            answer = label if submission.valid_answer(label,row.answer_format) else "skip"
            old_choices.append((answer,dated(i.at[k,"evidence"].split())))
        witnesses = [[(value,dated(refs)) for value,refs in family.get(k,[])] for family in programs]
        packet = confidence_features(row,incumbent,old_choices,retrieval[k]["raw"],retrieval[k]["background"],
                                     dates,score,witnesses,True)
        packets[k] = packet
        if k in gold:
            rewards[k] = [score.score_item(gold[k],candidate)["s"] for candidate in packet[0]]
    print("NTO_LISTWISE_PACKETS",len(packets),len(rewards),flush=True)

    folds = reader_folds(train_frame,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train_frame)),np.arange(len(train_frame),len(questions))))
    modes = (*models,"agreement") if do_route else models
    outputs = {f"{model}_{policy}":base.copy() for model in modes for policy in ("direct","guarded")}
    if do_route:
        outputs.update({f"{mode}_routed":base.copy() for mode in modes})
    confidence = defaultdict(dict)
    settings = []
    for fold,(fit,held) in enumerate(folds):
        ids = train_frame.index[fit]
        fit_keys = [k for k in ids if k in packets]
        to_predict = [k for k in questions.index[held] if k in packets]
        selected = choose_rules(ids,packets,rewards,groups,weights,formats,operations,score,fold,do_route,models)
        posteriors = {}
        for mode in models:
            model = train(fit_keys,packets,rewards,weights,mode,SEED+100+fold)
            posteriors[mode] = estimate(to_predict,packets,model,mode)
        for k in to_predict:
            choices = {mode:picked(posteriors[mode][k]) for mode in models}
            if do_route:
                choices["agreement"] = agreed(packets[k][0],{m:s[k] for m,s in posteriors.items()},formats[k],score)
            for mode,(j,diff) in choices.items():
                chosen = packets[k][0][j]
                values = chosen["answer"]," ".join(map(str,chosen["evidence"]))
                outputs[f"{mode}_direct"].loc[k] = values
                confidence[k][mode] = dict(prediction=chosen, margin=diff, unchanged=j==0)
                action = "skip" if chosen["answer"]=="skip" else "answer"
                rule = selected.get((mode,None))
                if j and rule and diff>=rule[1] and rule[0] in ("all",action):
                    outputs[f"{mode}_guarded"].loc[k] = values
                if do_route:
                    routed = selected.get((mode,operations[k]))
                    actual_action = "evidence" if chosen["answer"]==packets[k][0][0]["answer"] else action
                    if j and routed and diff>=routed[1] and routed[0] in ("all",actual_action):
                        outputs[f"{mode}_routed"].loc[k] = values
        settings.append({mode:dict(global_rule=selected.get((mode,None)),
                                   by_operation={g:r for (m,g),r in selected.items() if m==mode and g is not None})
                         for mode in modes})
        print("NTO_LISTWISE_FOLD",fold,len(to_predict),settings[-1],flush=True)

    def evaluate(frame):
        return {k:score.score_item(item,response(frame.at[k,"answer"],frame.at[k,"evidence"].split()))
                for k,item in gold.items()}

    baseline = evaluate(base)
    predictions = {name:evaluate(output) for name,output in outputs.items()}
    report = dict(baseline=score.total(baseline.values()), seed=SEED, settings=settings, hashes=hashes, arms={})
    for name, frame in outputs.items():
        files = {}
        for part,rows in (("train",train_frame),("test",test_frame)):
            out = frame.loc[rows.index]
            path = output/f"{name}-{part}.csv"
            out.to_csv(path)
            assert all(dates[int(p)]<=dates[rows.at[k,"asked_at"]] for k,r in out.evidence.items() for p in r.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.post_id))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part] = dict(changes=int(out.ne(base.loc[out.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after = predictions[name]
        comparison = name.replace("listwise","pointwise") if name.startswith("listwise") else "archive"
        if name.startswith("agreement"):
            comparison = name.replace("agreement","listwise")
        if name.startswith("anchor_delta"):
            comparison = name.replace("anchor_delta","listwise")
        compare = predictions.get(comparison,baseline)
        clusters = defaultdict(lambda:np.zeros(3))
        for k,r in baseline.items():
            clusters[groups[k]] += r["w"]*np.array([after[k]["s"]-r["s"],after[k]["s"]-compare[k]["s"],1.])
        b = np.array(list(clusters.values()))
        boot = b[np.random.default_rng(SEED).integers(len(b),size=(1200,len(b)))].sum(1)
        ci = np.quantile(100*boot[:,:2]/boot[:,2:3],[.025,.975],axis=0).T.tolist()
        report["arms"][name] = dict(S=score.total(after.values()),numeric=score.total([after[k] for k in rewards]),
                                    CI=ci[0],comparison=comparison,paired_comparison=ci[1],files=files)
    blob = json.dumps(confidence,sort_keys=True).encode()
    (output/"confidence.json").write_bytes(blob)
    report["confidence_sha256"] = sha256(blob).hexdigest()
    report["versions"] = dict(torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__)
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_LISTWISE_RESULT",{name:v["S"] for name,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        run()
