"""Compare existing predictions with an independent, blinded audit of sampled posts."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ad_semantic import HERE, ROOT, SOURCE, adjustments, original_splits, representation


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    joined = pd.concat([train, test], ignore_index=True)
    cache = np.load(HERE / "ad_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(cache["ids"], joined.id.to_numpy())
    x = representation(cache["vectors"], joined.channel)
    blind = pd.read_csv(HERE / "ad_blind.csv")
    blind["reader"] = list(map(int, (HERE / "ad_reader.txt").read_text().split()))
    audited = blind.loc[blind.reader >= 0, ["id", "reader"]]
    oof = pd.read_csv(HERE / "ad_timing_oof.csv.gz").query('scheme == "original"').set_index("id")
    records = []
    for i, (a, b) in enumerate(original_splits(train)["original"]):
        release = pd.read_csv(SOURCE / f"release_oof_original_{i}.csv").set_index("id")
        np.testing.assert_array_equal(release.index.to_numpy(), train.id.to_numpy()[b])
        p = LogisticRegression(C=20, max_iter=1600).fit(x[a], train.is_ad.iloc[a]).decision_function(x[b])
        semantic = rankdata(p) / (len(p) + 1)
        base = rankdata(release.release) / (len(release) + 1)
        values = pd.DataFrame({"id": release.index.to_numpy(), "base": base,
                               "semantic": semantic, "clock": oof.loc[release.index, "candidate"].to_numpy()})
        for name, p in adjustments(base, semantic):
            values[name] = p
        records.append(values)
    merged = pd.concat(records, ignore_index=True).merge(audited, on="id", validate="one_to_one").merge(
        train[["id", "is_ad"]], on="id", validate="one_to_one"
    )
    for k in (x for x in merged if x not in ("id", "reader", "is_ad")):
        print(k, round(roc_auc_score(merged.reader, merged[k]), 6),
              round(roc_auc_score(merged.is_ad, merged[k]), 6))
    print(pd.crosstab(merged.reader, merged.is_ad).to_string())
    merged.to_csv(HERE / "ad_blind_audit.csv", index=False)
