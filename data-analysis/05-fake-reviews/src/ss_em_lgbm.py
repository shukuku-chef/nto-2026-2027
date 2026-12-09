"""Semi-supervised Gaussian/Categorical Mixture (K=2) + 3-seed EM-LightGBM for Task 05 (Fake Reviews)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, softmax
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data-analysis/05-fake-reviews/data"
SUBS = ROOT / "data-analysis/05-fake-reviews/submissions"


def get_mix_feats(df, categories):
    cont = np.column_stack([
        np.log(df.text_len),
        np.log1p(df.days_after_purchase),
        np.log1p(df.reviewer_age_days),
        df.reviewer_5star_share / 100.0,
    ])
    cats = np.column_stack([
        df.rating - 1,
        df.n_photos.clip(upper=7),
        df.verified_purchase,
        df.reviewer_reviews.clip(upper=30) - 1,
        df.similar_reviews.clip(upper=12),
        df.has_link,
        df.hour,
        df.category.map({v: i for i, v in enumerate(categories)}),
    ])
    return cont, cats.astype(int)


def run_ss_mixture(a, b, extra, K=2, reg=0.025, alpha=1.5, unlab_w=0.75):
    categories = sorted(a.category.unique())
    parties = pd.concat([a, extra, b], ignore_index=True)
    raw, c = get_mix_feats(parties, categories)
    n, m = len(a), len(a) + len(extra)
    scale = StandardScaler().fit(raw[:n])
    x = scale.transform(raw)
    y = a.fake.to_numpy()
    annot_names = sorted(a.annotator_id.unique())
    codes = pd.Categorical(a.annotator_id, categories=annot_names).codes
    corr = a.groupby("annotator_id").apply(lambda g: g.fake.corr(g.reviewer_reviews), include_groups=False)
    rel = a.annotator_id.map(corr).to_numpy()
    init = np.where(rel < 0, 1 - y, y)
    init = np.where(np.abs(rel) > 0.12, 0.1 + 0.8 * init, 0.5)
    idx = np.argsort(np.argsort(a.reviewer_reviews.to_numpy() + 0.1 * x[:n, 1])) / n
    splits = np.exp(-8 * (idx[:, None] - (0.5 + np.arange(K)) / K) ** 2)
    splits /= splits.sum(1, keepdims=True)
    weights = np.column_stack([splits * (1 - init[:, None]), splits * init[:, None]])
    sizes = [5, 8, 2, 30, 13, 2, 24, 6]

    for _ in range(80):
        mass = weights.sum(0)
        loc = weights.T @ x[:n] / mass[:, None]
        covs, dists = [], []
        for k in range(2 * K):
            dx = x[:n] - loc[k]
            covs.append((dx.T * weights[:, k]) @ dx / mass[k] + np.eye(x.shape[1]) * reg)
            dists.append([(np.bincount(c[:n, j], weights=weights[:, k], minlength=sz) + alpha) for j, sz in enumerate(sizes)])
            dists[-1] = [v / v.sum() for v in dists[-1]]

        def score_mat(X_sub, C_sub):
            res = np.empty((len(X_sub), 2 * K))
            for k in range(2 * K):
                dev = X_sub - loc[k]
                res[:, k] = (
                    np.log(mass[k] / mass.sum())
                    - 0.5 * np.linalg.slogdet(covs[k])[1]
                    - 0.5 * np.einsum("ij,jk,ik->i", dev, np.linalg.inv(covs[k]), dev)
                )
                for j in range(len(sizes)):
                    res[:, k] += np.log(dists[k][j][C_sub[:, j]])
            return res

        sc = score_mat(x[:n], c[:n])
        pos = weights[:, K:].sum(1)
        probs = np.zeros((len(annot_names), 2))
        for g in range(len(annot_names)):
            use = codes == g
            for ci, w_c in enumerate([1 - pos, pos]):
                p_pos = (1 + np.dot(y[use], w_c[use])) / (2 + w_c[use].sum())
                probs[g, ci] = p_pos
                sc[use, ci * K:(ci + 1) * K] += np.log(np.where(y[use], p_pos, 1 - p_pos))[:, None]
        upd = softmax(sc, axis=1)
        if np.max(np.abs(upd - weights)) < 2e-5:
            weights = upd
            break
        weights = upd

    joint = score_mat(x, c)
    for _ in range(20):
        sc = joint[:m].copy()
        ln = np.where(y[:, None], probs[codes], 1 - probs[codes])
        sc[:n] += np.log(ln.repeat(K, axis=1))
        r = softmax(sc, axis=1)
        p = r[:n, K:].sum(1)
        for ci, mem in enumerate([1 - p, p]):
            probs[:, ci] = (1 + np.bincount(codes, weights=mem * y)) / (2 + np.bincount(codes, weights=mem))
        r[n:] *= unlab_w
        mass = r.sum(0)
        loc = r.T @ x[:m] / mass[:, None]
        covs, dists = [], []
        for k in range(2 * K):
            dx = x[:m] - loc[k]
            covs.append((dx.T * r[:, k]) @ dx / mass[k] + np.eye(x.shape[1]) * reg)
            dists.append([(np.bincount(c[:m, j], weights=r[:, k], minlength=sz) + alpha) for j, sz in enumerate(sizes)])
            dists[-1] = [v / v.sum() for v in dists[-1]]
        joint = score_mat(x, c)

    pred_b = logsumexp(joint[m:, K:], axis=1) - logsumexp(joint[m:, :K], axis=1)
    sc_a = joint[:n].copy()
    ln = np.where(y[:, None], probs[codes], 1 - probs[codes])
    sc_a += np.log(ln.repeat(K, axis=1))
    post_a = softmax(sc_a, axis=1)[:, K:].sum(1)
    return pred_b, post_a


def make_tab(df):
    X = pd.get_dummies(df[["category"]], dtype=float)
    for col in [
        "rating", "text_len", "n_photos", "days_after_purchase", "verified_purchase",
        "reviewer_reviews", "reviewer_age_days", "reviewer_5star_share", "similar_reviews", "has_link", "hour",
    ]:
        X[col] = df[col].astype(float)
    X["log_text"] = np.log(df["text_len"])
    X["log_days"] = np.log1p(df["days_after_purchase"])
    X["log_age"] = np.log1p(df["reviewer_age_days"])
    X["log_rev"] = np.log1p(df["reviewer_reviews"])
    X["rev_rate"] = df["reviewer_reviews"] / np.maximum(1, df["reviewer_age_days"])
    return X


def main():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    sam = pd.read_csv(DATA / "sample_submission.csv")
    X_tr, X_te = make_tab(tr), make_tab(te)
    te_mix, post_full = run_ss_mixture(tr, te, te, K=2)
    te_lgb_folds = []
    for seed in (17, 55109, 19067):
        m = lgb.LGBMRegressor(
            objective="cross_entropy", n_estimators=300, learning_rate=0.03,
            num_leaves=15, min_child_samples=40, reg_lambda=10.0,
            subsample=0.8, colsample_bytree=0.8, verbose=-1, random_state=seed,
        )
        m.fit(X_tr, post_full)
        te_lgb_folds.append(logit(np.clip(m.predict(X_te), 1e-6, 1 - 1e-6)))
    pred = expit(0.75 * te_mix + 0.25 * np.mean(te_lgb_folds, axis=0))
    out_path = SUBS / "2026-12-07-candidate-task05_ss_em_lgbm.csv"
    sam.assign(fake=pred).to_csv(out_path, index=False)
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()
