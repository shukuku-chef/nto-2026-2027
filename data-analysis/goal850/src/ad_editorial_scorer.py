"""Compare a reader with the accepted model on a second human-reviewed sample."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from ad_completion import likelihood
from ad14_evaluate import HERE, ROOT, adjust, rank
from ad_semantic import SOURCE, adjustments, original_splits, representation


def accepted(train, test, chosen):
    both = pd.concat([train, test], ignore_index=True)
    cache = np.load(HERE / "ad_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(cache["ids"], both.id)
    vectors = representation(cache["vectors"], both.channel)
    pieces = []
    for i, (a, b) in enumerate(original_splits(train)["original"]):
        release = pd.read_csv(SOURCE / f"release_oof_original_{i}.csv").set_index("id")
        np.testing.assert_array_equal(release.index, train.id.iloc[b])
        matched = release.index.isin(chosen)
        if matched.any():
            learner = LogisticRegression(C=20, max_iter=1600).fit(vectors[a], train.is_ad.iloc[a])
            semantic = rank(learner.decision_function(vectors[b]))
            adjusted = dict(adjustments(rank(release.release), semantic))["centre"]
            pieces.append(pd.Series(adjusted[matched], index=release.index[matched]))
    return pd.concat(pieces).loc[chosen]


def main(source):
    train, test = [pd.read_csv(ROOT / "data/9" / f"{name}.csv") for name in ("train", "test")]
    plan = pd.read_csv(HERE / "ad_editorial_plan.csv").query('source == "train"').set_index("case")
    audit = pd.read_csv(HERE / "ad_editorial_answers.tsv", sep="\t", header=None, names=["case", "judge"]).set_index("case")
    control = plan.join(audit, validate="one_to_one").set_index("id").join(train.set_index("id")[["is_ad"]])
    previous = pd.read_csv(HERE / "ad_blind_audit.csv", usecols=["id"])
    assert len(control) == 55 and not control.index.isin(previous.id).any() and control.judge.notna().all()
    control["accepted"] = accepted(train, test, control.index)
    name = source.resolve().name.lower()
    cache = np.load(HERE / f"ad_completion_{name}_validation.npz", allow_pickle=False)
    raw = pd.Series(cache["raw"], index=cache["ids"])
    missing = control.loc[~control.index.isin(raw.index)]
    if len(missing):
        assert torch.cuda.is_available()
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                                   device_map={"": 0}, attn_implementation="sdpa").eval()
        extra = likelihood(model, tokenizer, missing.text.fillna(""))
        raw = pd.concat([raw, pd.Series(extra, index=missing.index)])
    control["raw"] = raw.loc[control.index]
    assert control.raw.notna().all() and np.isfinite(control.raw).all()
    forecasts = {"accepted": control.accepted, "reader": control.raw,
                 **adjust(control.accepted.to_numpy(), control.raw.to_numpy())}
    for case, truth, use in [("strong human", control.judge.gt(0), control.judge.abs().eq(2)),
                             ("all human", control.judge.gt(0), control.judge.ne(0)),
                             ("marked label", control.is_ad, np.ones(len(control), bool))]:
        print(case, int(use.sum()), {key: round(roc_auc_score(truth[use], np.asarray(value)[use]), 6)
                                     for key, value in forecasts.items()}, flush=True)
    control[["judge", "is_ad", "accepted", "raw"]].to_csv(HERE / f"ad_editorial_{name}_scores.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    main(parser.parse_args().model_directory)
