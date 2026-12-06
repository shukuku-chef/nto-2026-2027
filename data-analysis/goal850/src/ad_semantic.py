"""Evaluate multilingual semantic features in label-shift and campaign splits."""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ad_timing import HERE, ROOT, SOURCE, contextual, fit_timing, original_splits, stress_splits, thin

SECOND = ROOT / "work/C/second"
sys.path.insert(0, str(SECOND))
from experiment import folds, scenario_masks


def representation(vectors, channel):
    centered = vectors.copy()
    for _, positions in channel.groupby(channel, sort=False).indices.items():
        group = vectors[positions]
        center = group.sum(axis=0) / (len(positions) + 10)
        centered[positions] = group - center
    return np.column_stack([vectors, .8 * centered])


def adjustments(base_rank, semantic_rank):
    base = logit(base_rank)
    sem = logit(semantic_rank) - np.median(logit(semantic_rank))
    middle = 4 * base_rank * (1 - base_rank)
    yield "incumbent_plus_0.07", expit(base + .07 * sem)
    yield "incumbent_plus_0.15", expit(base + .15 * sem)
    yield "incumbent_plus_0.3", expit(base + .30 * sem)
    yield "clipped", expit(base + .22 * np.clip(sem, -2.8, 2.8))
    yield "centre", expit(base + (.05 + .23 * middle) * np.clip(sem, -3.2, 3.2))
    yield "raise_only", expit(base + .26 * np.clip(sem - base, 0, 3.5))


def submission(variant):
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    joined = pd.concat([train, test], ignore_index=True)
    cache = np.load(HERE / "ad_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(cache["ids"], joined.id)
    x = representation(cache["vectors"], joined.channel)
    head = LogisticRegression(C=20, max_iter=1600).fit(x[:len(train)], train.is_ad)
    independent = rankdata(head.decision_function(x[len(train):])) / (len(test) + 1)
    incumbent = pd.read_csv(ROOT / "outbox/C_9_v3.csv")
    np.testing.assert_array_equal(incumbent.id, test.id)
    base = rankdata(incumbent.is_ad) / (len(test) + 1)
    result = incumbent.assign(is_ad=dict(adjustments(base, independent))[variant])
    suffix = "semantic" if variant == "incumbent_plus_0.07" else variant.replace(".", "_")
    result.to_csv(HERE / f"task_09_{suffix}.csv", index=False)


def evaluate():
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    joined = pd.concat([train, test], ignore_index=True)
    cache = np.load(HERE / "ad_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(cache["ids"], joined.id)
    text = representation(cache["vectors"], joined.channel)
    context = contextual(joined)
    split = {**original_splits(train), **{k: [v] for k, v in stress_splits(train).items()}}
    keep = {"original", "channels", "time", "random_fresh", "thinned", "symmetric_gap14", "past_only_gap14"}
    plans = []
    for name in sorted(keep):
        for i, (a, b) in enumerate(split[name]):
            heldout = pd.read_csv(SOURCE / f"release_oof_{name}_{i}.csv").set_index("id")
            training = thin(train.iloc[a]) if name == "thinned" else train.iloc[a]
            plans.append((name, i, a, b, training.is_ad.to_numpy(), heldout.release.to_numpy(),
                          heldout.unique_campaign.to_numpy(), heldout.index))
    cases = scenario_masks(train)
    for name, (a, b) in folds(train).items():
        for kind in ("native", "direct"):
            risk, hide = cases[kind]
            y_train = train.is_ad.to_numpy()[a].copy()
            y_train[hide[a]] = 0
            heldout = pd.read_csv(SECOND / f"{name}_{kind}.csv").set_index("id")
            plans.append((f"{name}_{kind}", 0, a, b, y_train, heldout.v3.to_numpy(),
                          risk[b] & ((heldout.truth.to_numpy() == 0) | hide[b]), heldout.index))
    report = []
    for name, run, a, b, labels, baseline, subselection, ids in plans:
        np.testing.assert_array_equal(ids, train.id.iloc[b])
        target = train.is_ad.to_numpy()[b]
        correction = fit_timing(context.loc[train.id.iloc[a]], labels)(context.loc[ids])
        base_rank = rankdata(baseline) / (len(b) + 1)
        timing = expit(logit(base_rank) + .10 * correction)
        clf = LogisticRegression(C=20, max_iter=1600).fit(text[a], labels)
        semantic = clf.decision_function(text[b])
        semantic_rank = rankdata(semantic) / (len(b) + 1)
        contrast = logit(semantic_rank) - np.median(logit(semantic_rank))
        p = {"incumbent": baseline, "timing": timing, "semantic": semantic}
        p.update({f"timing_plus_{w}": expit(logit(timing) + w * contrast) for w in (.07, .15, .30)})
        p.update(adjustments(base_rank, semantic_rank))
        for variant, score in p.items():
            use = subselection.astype(bool)
            report.append(dict(scheme=name, run=run, model=variant, auc=roc_auc_score(target, score),
                               segment_auc=roc_auc_score(target[use], score[use])))
    scores = pd.DataFrame(report)
    scores.to_csv(HERE / "ad_semantic_cv.csv", index=False)
    summary = scores.pivot_table(index="model", columns="scheme", values="auc")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", action="store_true")
    parser.add_argument("--variant", default="incumbent_plus_0.07")
    args = parser.parse_args()
    if args.submission:
        submission(args.variant)
    else:
        evaluate()
