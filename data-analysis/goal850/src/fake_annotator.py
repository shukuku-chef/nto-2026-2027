"""Use the consistently inverted annotator as a possible high-reliability reference."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/C/5"))
from mixture import mixture

COUNT_FIELDS = ["text_len", "n_photos", "days_after_purchase", "reviewer_reviews",
                "reviewer_age_days", "similar_reviews"]
FIELDS = ["rating", "verified_purchase", "reviewer_5star_share", "has_link", "sin_hour", "cos_hour"]


def engineering(raw):
    features = raw.drop(columns=["fake", "id", "annotator_id"], errors="ignore").copy()
    features[COUNT_FIELDS] = np.log1p(features[COUNT_FIELDS])
    time = features.pop("hour") * (2 * np.pi / 24)
    return features.assign(sin_hour=np.sin(time), cos_hour=np.cos(time))


def comparison(train, query):
    reference = mixture(train, query, 2)
    yield "mixture", reference
    category = train.annotator_id
    oriented = np.where(category == "A03", 1 - train.fake, train.fake)
    x, q = engineering(train), engineering(query)
    design = ColumnTransformer([
        ("numeric", make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                  StandardScaler()), COUNT_FIELDS + FIELDS),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["category"]),
    ])
    known, unknown = design.fit_transform(x), design.transform(q)
    for strength in (1, 4, 12, 100):
        weights = np.where(category == "A03", strength, np.where(category == "A07", 0., 1.))
        weights *= len(train) / weights.sum()
        model = LogisticRegression(C=.018, max_iter=500).fit(known, oriented, sample_weight=weights)
        p = model.decision_function(unknown)
        yield f"weighted_{strength}", p
        yield f"mixed_{strength}", .75 * reference + .25 * p


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/5/train.csv")
    all_scores = []
    for seed in (17, 55109, 19067):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        keys = train.annotator_id + train.fake.astype(str)
        for fold, (a, b) in enumerate(cv.split(train, keys)):
            validation = train.iloc[b]
            verified = validation.annotator_id == "A03"
            others = ~validation.annotator_id.isin(["A03", "A07"])
            y = np.where(verified, 1 - validation.fake, validation.fake)
            for name, score in comparison(train.iloc[a], validation):
                for segment, mask in (("A03", verified), ("other", others)):
                    all_scores.append(dict(seed=seed, fold=fold, model=name, segment=segment,
                                           auc=roc_auc_score(y[mask], score[mask])))
    results = pd.DataFrame(all_scores)
    results.to_csv(HERE / "fake_annotator_cv.csv", index=False)
    print(results.pivot_table(index="model", columns=["segment", "seed"], values="auc").to_string())
