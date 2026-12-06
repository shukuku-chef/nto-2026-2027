"""Select stronger semantic ad rankings using heldout and masked-label comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from colab_artifact import persisted_cell
from ad_semantic import adjustments, representation
from ad_uncertainty import auc_draws
from experiment import folds, scenario_masks


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / "work/C/second"
CONFIGS = {"flat": (.23, 0.), "middle": (.10, .45), "strong_middle": (.15, .65)}


def rank(value):
    return rankdata(value) / (len(value) + 1)


def adjust(previous, raw):
    order = rank(previous)
    reader_rank = rank(raw)
    sem = np.clip(logit(reader_rank), -3.2, 3.2)
    emphasis = 4 * order * (1 - order)
    variants = {name: expit(logit(order) + (low + extra * emphasis) * sem)
                for name, (low, extra) in CONFIGS.items()}
    # Interpret a strong reader as evidence about unmarked promotions in uncertain rows.
    use = (order >= .50) & (order <= .95)
    positive = use & (reader_rank >= .84)
    negative = use & (reader_rank <= .16)
    variants["strong_promotion"] = expit(logit(order) + .65 * positive)
    variants["only_confident"] = expit(logit(order) + .65 * positive - .50 * negative)
    return variants


def preset():
    rng = np.random.default_rng(744703)
    targets = [pd.read_csv(BENCH / f"{name}_natural.csv").id.to_numpy() for name in ("random", "future")]
    manual = pd.read_csv(HERE / "ad_blind_audit.csv").id.to_numpy()
    return np.sort(np.unique(np.r_[*[rng.choice(group, size=1050, replace=False) for group in targets], manual]))


def prepare():
    path = HERE / "NTO-AD850-Post14.ipynb"
    notebook = json.loads(path.read_text())
    source = (HERE / "ad14_reader.py").read_text().replace("AUDIT_IDS = ()", f"AUDIT_IDS = {tuple(preset().tolist())}")
    cells = [f for f in notebook["cells"] if f["cell_type"] == "code"]
    cells[0]["source"] = persisted_cell(source, ("ad14_all.npz",)).splitlines(keepends=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    print("Frozen reader validation rows", len(preset()))


def accepted_baselines():
    train, test = [pd.read_csv(ROOT / "data/9" / f"{name}.csv") for name in ("train", "test")]
    frame = pd.concat([train, test], ignore_index=True)
    cache = np.load(HERE / "ad_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(cache["ids"], frame.id)
    vocabulary = representation(cache["vectors"], frame.channel)
    cases = scenario_masks(train)
    labels = train.is_ad.to_numpy()
    for split, (a, b) in folds(train).items():
        for masking in ("natural", "native", "direct"):
            data = pd.read_csv(BENCH / f"{split}_{masking}.csv").set_index("id")
            np.testing.assert_array_equal(data.index, train.id.iloc[b])
            muted = labels[a].copy()
            muted[cases[masking][1][a]] = 0
            calibrated = LogisticRegression(C=20, max_iter=1600).fit(vocabulary[a], muted)
            semantic_rank = rank(calibrated.decision_function(vocabulary[b]))
            data["accepted"] = dict(adjustments(rank(data.v3), semantic_rank))["centre"]
            yield split, masking, data


def evaluate(path, report_path=HERE / "ad14_cv.csv"):
    output = np.load(path, allow_pickle=False)
    has_test = "test" in output.files
    score_key, id_key = ("valid", "valid_ids") if has_test else ("raw", "ids")
    validation = pd.Series(output[score_key], index=output[id_key], name="reader")
    np.testing.assert_array_equal(np.sort(validation.index), preset())
    assert validation.index.is_unique and np.isfinite(validation).all()
    if has_test:
        assert np.isfinite(output["test"]).all()
    records = []
    observed_channels = pd.read_csv(ROOT / "data/9/train.csv", usecols=["channel"]).channel.unique()
    channel_ids = {name: i for i, name in enumerate(sorted(observed_channels))}
    rng = np.random.default_rng(744703)
    resamples = rng.multinomial(len(channel_ids), np.full(len(channel_ids), 1 / len(channel_ids)), size=1600)
    bootstrap = {}

    def comparison(data, split, masking, baseline, goal):
        # Ranks are fitted before restricting to the masked positives and matched negatives.
        reader = data.reader.to_numpy()
        native = data[baseline].to_numpy()
        variants = {"baseline": native, **adjust(native, reader)}
        if split != "manual":
            groups = data.channel.map(channel_ids).to_numpy()
            truth = data[goal].to_numpy()
            original = auc_draws(truth, native, groups, resamples)
            for name, score in variants.items():
                if name != "baseline":
                    paired = auc_draws(truth, score, groups, resamples) - original
                    bootstrap.setdefault(name, []).append(paired)
        for variant, score in variants.items():
            records.append(dict(split=split, masking=masking, variant=variant, rows=len(data),
                                score=roc_auc_score(data[goal], score)))
            if masking in ("native", "direct"):
                matched = data.type_at_risk & (data.truth.eq(0) | data.masked_positive)
                records.append(dict(split=split, masking=masking + " matched", variant=variant,
                                    rows=int(matched.sum()), score=roc_auc_score(data.loc[matched, goal], score[matched])))

    for split, masking, frame in accepted_baselines():
        joined = frame.join(validation, how="inner", validate="one_to_one")
        comparison(joined, split, masking, "accepted", "truth")
    manual = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id").rename(columns={"reader": "judge"})
    comparison(manual.join(validation, validate="one_to_one"), "manual", "unmasked", "centre", "judge")

    report = pd.DataFrame(records)
    report.to_csv(report_path, index=False)
    table = report.pivot(index=["split", "masking"], columns="variant", values="score")
    delta = (table.drop(columns="baseline").T - table.baseline).T
    print(delta.round(6).to_string())
    full = ~delta.index.get_level_values("masking").str.endswith(" matched")
    official = delta.index.get_level_values("split") != "manual"
    confidence = pd.Series({name: np.nanquantile(np.nanmean(gains, axis=0), .10)
                            for name, gains in bootstrap.items()})
    print("10th percentile of paired gains across resampled channels:", confidence.round(6).to_dict())
    qualified = ((delta.loc[full & official].min() >= -.001)
                 & (delta.loc[full & official].mean() >= .003)
                 & (delta.loc[~full].mean() >= .004)
                 & (delta.loc[~official].iloc[0] >= 0)
                 & (confidence >= 0))
    if qualified.any():
        choice = delta.loc[full & official, qualified].mean().idxmax()
        if not has_test:
            print("Validation selected", choice, "test scores pending")
            return choice
        base = pd.read_csv(HERE / "task_09_centre.csv")
        np.testing.assert_array_equal(base.id, output["test_ids"])
        score = adjust(base.is_ad, output["test"])[choice]
        base.assign(is_ad=score).to_csv(HERE / "task_09_reader.csv", index=False)
        print("Saved", choice)
        return choice


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    evaluate(args.output) if args.output else prepare()
