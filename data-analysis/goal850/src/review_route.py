"""Learn when to prefer the independent Qwen reader to the topic ensemble."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from review_evaluate import HERE, inputs, designs, stable_pred


def input_context(frame):
    text = frame.text.fillna("")
    return np.column_stack([
        (frame.rating.to_numpy() - 3) / 2,
        np.log1p(text.str.len()),
        np.log1p(text.str.count(r"[.!?]")),
        np.log1p(text.str.count(r"\\n|\n")),
    ])


def predictions(design, raw, y, a, b):
    base = stable_pred(design, y, a, b)
    base /= base.sum(axis=1, keepdims=True)
    model = LogisticRegression(C=.08, max_iter=1500).fit(raw[a], y[a])
    return base, model.predict_proba(raw[b])


def features(base, challenger, experts, context):
    old = base.argmax(axis=1)
    new = challenger.argmax(axis=1)
    rows = np.arange(len(old))
    votes = experts.argmax(axis=2)
    previous_support = (votes == old[:, None]).mean(1)
    second_support = (votes == new[:, None]).mean(1)

    def named(probability, first, second):
        highest = probability[rows, first]
        runner = probability[rows, second]
        return highest, runner, highest - runner

    old_evidence = named(base, old, new)
    new_evidence = named(challenger, new, old)
    local_expert_ratio = experts[rows, :, new] - experts[rows, :, old]
    # Share evidence across topic pairs while allowing for margins and expert disagreement.
    x = np.column_stack([*old_evidence, *new_evidence, previous_support, second_support,
                         np.clip(local_expert_ratio, -7, 7), np.eye(6)[old], np.eye(6)[new], context])
    return x, old, new


def run_fold(design, raw, context, y, a, b):
    old_out = np.empty((len(a), 6))
    new_out = np.empty((len(a), 6))
    inner = StratifiedKFold(4, shuffle=True, random_state=800217).split(a, y[a])
    for training, validation in inner:
        old_out[validation], new_out[validation] = predictions(design, raw, y, a[training], a[validation])
    previous, proposal = predictions(design, raw, y, a, b)
    experts = design[2]
    x, old, new = features(old_out, new_out, experts[a], context[a])
    observed = y[a]
    matches = (old != new) & ((old == observed) | (new == observed))
    outcome = new == observed
    gate = make_pipeline(StandardScaler(), LogisticRegression(C=.06, max_iter=1000))
    gate.fit(x[matches], outcome[matches])
    x_result, before, possible = features(previous, proposal, experts[b], context[b])
    credibility = gate.predict_proba(x_result)[:, 1]
    result = {"stack": before}
    for threshold in (.50, .58, .66):
        result[f"selector_{threshold}"] = np.where(credibility >= threshold, possible, before)
    for weight in (.1, .2):
        result[f"mix_{weight}"] = ((1 - weight) * previous + weight * proposal).argmax(axis=1)
    return result


def main():
    train, test, sample = inputs(10)
    frame = pd.concat([train, test], ignore_index=True)
    y = train.topic.to_numpy()
    design = designs(frame)
    context = input_context(frame)
    arrays = np.load(HERE / "review14_complete.npz", allow_pickle=False)
    np.testing.assert_array_equal(arrays["ids"], frame.id)
    raw = log_softmax(arrays["detailed"], axis=1).clip(-18, 0)
    order = np.argsort(train.id.to_numpy())
    plans = {
        "random": StratifiedKFold(5, shuffle=True, random_state=537109).split(train, y),
        "rubrics": StratifiedGroupKFold(5, shuffle=True, random_state=93).split(train, y, train.rubrics.fillna("")),
        "blocked_ids": ((order[a], order[b]) for a, b in KFold(5).split(order)),
    }
    rows = []
    for name, split in plans.items():
        for i, (a, b) in enumerate(split):
            variants = run_fold(design, raw, context, y, a, b)
            for k, p in variants.items():
                rows.append(dict(scheme=name, fold=i, name=k, matches=np.count_nonzero(p == y[b]), n=len(b)))
        print("finished", name, flush=True)
    report = pd.DataFrame(rows)
    report.to_csv(HERE / "review_route_cv.csv", index=False)
    table = report.groupby(["name", "scheme"])[["matches", "n"]].sum()
    accuracy = (table.matches / table.n).unstack(level=1)
    gain = accuracy - accuracy.loc["stack"]
    print(accuracy.to_string())
    possible = gain.loc[gain.index.str.startswith("selector")]
    significant = (possible.min(axis=1) >= .0025) & (possible.mean(axis=1) >= .006)
    if significant.any():
        best = possible.loc[significant].mean(axis=1).idxmax()
        variants = run_fold(design, raw, context, y, np.arange(len(train)), np.arange(len(train), len(frame)))
        np.testing.assert_array_equal(sample.id, test.id)
        sample.assign(topic=variants[best]).to_csv(HERE / "task_10_review_route.csv", index=False)
        print("selected", best, flush=True)


if __name__ == "__main__":
    main()
