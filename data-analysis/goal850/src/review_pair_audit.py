"""Assess a blinded choice between the two already plausible review topics."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold

from review_evaluate import HERE, inputs, designs, stable_pred


def build():
    train, test, _ = inputs(10)
    frame = pd.concat([train, test], ignore_index=True)
    y = train.topic.to_numpy()
    design = designs(frame)
    scores = np.empty((len(frame), 6))
    split = StratifiedGroupKFold(5, shuffle=True, random_state=93).split(train, y, train.rubrics.fillna(""))
    for a, b in split:
        scores[b] = stable_pred(design, y, a, b)
    scores[len(train):] = stable_pred(design, y, np.arange(len(train)), np.arange(len(train), len(frame)))
    order = np.argsort(scores, axis=1)
    maxima = np.take_along_axis(scores, order[:, -2:], axis=1)
    pair = np.sort(order[:, -2:], axis=1)
    proposal = frame[["id", "rating", "rubrics", "text"]].copy()
    proposal = proposal.assign(base=order[:, -1], first=pair[:, 0], second=pair[:, 1],
                               margin=maxima[:, 1] - maxima[:, 0], source=np.where(frame.topic.notna(), "train", "test"))
    covered = pd.read_csv(HERE / "review_blind.csv").id
    all_train = proposal.loc[proposal.source.eq("train") & ~proposal.id.isin(covered)]
    test_selection = proposal.loc[proposal.source.eq("test") & (proposal.margin <= .24)]
    result = all_train.loc[all_train.margin <= .24].sample(n=120, random_state=92601).reset_index(drop=True)
    result.index.name = "case"
    result.to_csv(HERE / "review_pair_control.csv")
    test_selection.to_csv(HERE / "review_pair_test_plan.csv", index=False)
    print("heldout", len(result), "test eligible", len(test_selection))


def report():
    train, _, _ = inputs(10)
    data = pd.read_csv(HERE / "review_pair_control.csv").merge(train[["id", "topic"]], on="id", validate="one_to_one")
    answers = pd.read_csv(HERE / "review_pair_answers.tsv", sep="\t", header=None, names=["case", "reader"])
    done = data.merge(answers, on="case", validate="one_to_one")
    assert (done.reader.eq(-1) | done.reader.eq(done["first"]) | done.reader.eq(done["second"])).all()
    done["choice"] = np.where(done.reader.eq(-1), done.base, done.reader)
    done["previous"] = done.base.eq(done.topic)
    done["new"] = done.choice.eq(done.topic)
    done["fixed"] = done.new & ~done.previous
    done["lost"] = ~done.new & done.previous
    done["margin_group"] = pd.cut(done.margin, [-1, .075, .15, .24])
    print(done.groupby("margin_group", observed=True)[["previous", "new", "fixed", "lost"]].agg(["size", "sum"]).to_string())
    fixed, lost = int(done.fixed.sum()), int(done.lost.sum())
    p = binomtest(fixed, fixed + lost, .5, alternative="greater").pvalue if fixed + lost else 1.
    print("fixed", fixed, "lost", lost, "p", round(p, 5), "skipped", int(done.reader.eq(-1).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    report() if parser.parse_args().report else build()
