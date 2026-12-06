"""Use inner out-of-fold predictions to learn whether to replace an answer."""

import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


def replacement_features(anchor, options, report, votes, score):
    proposed = report["prediction"]
    a, valid_a = score.norm(anchor["answer"], "number")
    b, valid_b = score.norm(proposed["answer"], "number")
    if valid_a and valid_b and score.correct(a, b, "number"):
        return None
    before_sources = {int(p) for p in anchor["evidence"].split()}
    relevant = [row for row in options if valid_a and
                score.correct(score.norm(row.prediction["answer"], "number")[0], a, "number")]
    proof_support = set(report["sources"])
    agreement = sum(score.correct(x, b, "number") for x, okay in votes if okay and valid_b)
    old_agreement = sum(score.correct(x, a, "number") for x, okay in votes if okay and valid_a)
    masses = report["answer_mass"]
    old_mass = sum(p for answer,p in masses.items() if valid_a and
                   score.correct(score.norm(answer,"number")[0], a, "number"))
    distance = abs(a-b)/max(1.,abs(a),abs(b)) if isinstance(a,float) and isinstance(b,float) else 0
    if not math.isfinite(distance):
        distance = 0
    return [report["confidence"],report["rival"],report["confidence"]-report["rival"],
            old_mass,report["confidence"]-old_mass,agreement,old_agreement,distance,
            len(before_sources),len(proof_support),len(before_sources & proof_support),
            max((len(set(row.sources)&before_sources) for row in relevant),default=0),
            math.log1p(len(relevant)),len(proposed["evidence"]),valid_a,
            *(report["operator"]==op for op in range(20)),*report["local"]]


def guarded_program_gate(bank, fit_gold, train, held, groups, anchors, shadow,
                         ballots, score, details, listwise_selection):
    folds = GroupKFold(3).split(train,groups=groups.loc[train.index])
    predictions = {}
    for fold,(fit_i,val_i) in enumerate(folds):
        dev,val=train.iloc[fit_i],train.iloc[val_i]
        assert set(groups.loc[dev.index]).isdisjoint(groups.loc[val.index])
        visible={key:fit_gold[key] for key in dev.index}
        listwise_selection(bank,visible,val,anchors[0].loc[val.index],score,proof_details=predictions)
        print("Inner gate fold",fold,len(predictions),flush=True)
    training, rewards, weights = [],[],[]
    for key,report in predictions.items():
        truth=fit_gold[key]
        forecast=score.score_item(truth,report["prediction"])["s"]
        for existing in anchors:
            row=existing.loc[key]
            vec=replacement_features(row,bank[key],report,ballots[key],score)
            if vec is None:
                continue
            before=score.score_item(truth,dict(answer=row.answer,evidence=row.evidence.split()))["s"]
            training.append(vec)
            rewards.append(forecast-before)
            weights.append(truth["_w"]/len(anchors))
    if not training:
        return {"gain-gated":shadow.copy()}
    model=HistGradientBoostingRegressor(max_iter=100,learning_rate=.06,max_leaf_nodes=7,
                                        min_samples_leaf=30,l2_regularization=1.5,random_state=42)
    guarded=shadow.copy()
    with threadpool_limits(limits=2):
        model.fit(training,rewards,sample_weight=np.asarray(weights)/np.mean(weights))
        for key in held.index.intersection(details):
            report=details[key]
            vec=replacement_features(shadow.loc[key],bank[key],report,ballots[key],score)
            if vec is None:
                continue
            gain = model.predict([vec])[0]
            if gain >= .18:
                answer=report["prediction"]
                guarded.loc[key]=(answer["answer"]," ".join(map(str,answer["evidence"])))
    return {"gain-gated":guarded}
