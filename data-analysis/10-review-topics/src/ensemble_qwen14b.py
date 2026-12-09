"""Merge 5-fold Qwen3-14B QLoRA outputs from parallel Colab runners + BGE-M3 + ruRoberta-large + TF-IDF for Task 10."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/home/ig/nto-2026-2027")
DATA = ROOT / "data-analysis/10-review-topics/data"
SUBS = ROOT / "data-analysis/10-review-topics/submissions"
OUT_DIR = ROOT / "runs/ad_colab/outputs"
SEED = 537109


def cal_probs(logits, T):
    return softmax(logits / max(T, 0.05), axis=1)


def load_merged_qwen14b(n_tr, n_te, splits):
    oof = np.zeros((n_tr, 6), dtype=np.float32)
    filled = np.zeros(n_tr, dtype=bool)
    te_folds = np.zeros((5, n_te, 6), dtype=np.float32)
    te_filled = np.zeros(5, dtype=bool)

    sources = [
        OUT_DIR / "task10_qwen3_14b_oof_test.npz",
        OUT_DIR / "f12" / "task10_qwen3_14b_oof_test.npz",
        OUT_DIR / "f34" / "task10_qwen3_14b_oof_test.npz",
    ]
    for src in sources:
        if not src.exists():
            continue
        d = np.load(src, allow_pickle=False)
        f_mask = d["oof_filled"]
        for f, (_, va_idx) in enumerate(splits):
            if f_mask[va_idx].all() and not filled[va_idx].all():
                oof[va_idx] = d["oof_logits"][va_idx]
                filled[va_idx] = True
                te_folds[f] = d["test_logits_folds"][f]
                te_filled[f] = True
                print(f"Loaded Qwen3-14B fold {f} from {src.parent.name}/{src.name}")
    return oof, filled, te_folds, te_filled


def compute_tfidf_oof_test(tr, te, y, splits):
    oof = np.zeros((len(tr), 6), dtype=np.float64)
    te_folds = np.zeros((5, len(te), 6), dtype=np.float64)
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True)
    X_all = hstack([
        vw.fit_transform(pd.concat([tr["text"], te["text"]], ignore_index=True).fillna("")),
        vc.fit_transform(pd.concat([tr["text"], te["text"]], ignore_index=True).fillna("")),
    ]).tocsr()
    X_tr_all = X_all[:len(tr)]
    X_te_all = X_all[len(tr):]
    for f, (a, b) in enumerate(splits):
        clf = LogisticRegression(C=1.5, max_iter=1000).fit(X_tr_all[a], y[a])
        oof[b] = clf.predict_proba(X_tr_all[b])
        te_folds[f] = clf.predict_proba(X_te_all)
    return oof, te_folds.mean(axis=0)


def main():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    sam = pd.read_csv(DATA / "sample_submission.csv")
    y = tr["topic"].to_numpy(dtype=np.int64)
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(tr, y))

    q_oof, q_filled, q_te_folds, q_te_filled = load_merged_qwen14b(len(tr), len(te), splits)
    if not q_filled.any():
        print("No Qwen3-14B folds found.")
        return

    b_d = np.load(OUT_DIR / "task10_bge_m3.npz", allow_pickle=False)
    r_d = np.load(OUT_DIR / "task10_ruroberta_large.npz", allow_pickle=False)
    b_oof, b_te = b_d["oof_logits"], b_d["test_logits_folds"].mean(axis=0)
    r_oof, r_te = r_d["oof_logits"], r_d["test_logits_folds"].mean(axis=0)

    tf_oof, tf_te = compute_tfidf_oof_test(tr, te, y, splits)

    # Evaluate strictly on q_filled rows so all models are compared apples-to-apples
    mask = q_filled
    ym = y[mask]
    q_te = q_te_folds[q_te_filled].mean(axis=0)

    print(f"\n=== Evaluation on {mask.sum()}/{len(y)} OOF rows ({q_te_filled.sum()}/5 test folds) ===")
    raw_models = {
        "qwen3_14b": (q_oof[mask], q_te, True),
        "bge_m3": (b_oof[mask], b_te, True),
        "ruroberta": (r_oof[mask], r_te, True),
    }

    cal_oof, cal_te = {}, {}
    for name, (oof_m, te_m, is_logits) in raw_models.items():
        res = minimize(lambda T: log_loss(ym, cal_probs(oof_m, T[0]), labels=list(range(6))), [1.0], bounds=[(0.1, 5.0)])
        T_opt = float(res.x[0])
        cal_oof[name] = cal_probs(oof_m, T_opt)
        cal_te[name] = cal_probs(te_m, T_opt)
        acc = accuracy_score(ym, cal_oof[name].argmax(1))
        print(f"  {name:12s}: acc={acc:.5f} T={T_opt:.3f} ll={res.fun:.5f}")

    cal_oof["tfidf"] = tf_oof[mask]
    cal_te["tfidf"] = tf_te
    print(f"  {'tfidf':12s}: acc={accuracy_score(ym, cal_oof['tfidf'].argmax(1)):.5f} ll={log_loss(ym, cal_oof['tfidf']):.5f}")

    names = ["qwen3_14b", "bge_m3", "ruroberta", "tfidf"]
    def loss_fn(w):
        w = np.maximum(w, 0)
        w = w / (w.sum() + 1e-12)
        p = sum(w[i] * cal_oof[names[i]] for i in range(len(names)))
        return log_loss(ym, p, labels=list(range(6)))

    res = minimize(loss_fn, [0.5, 0.25, 0.15, 0.10], bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w /= w.sum()
    print("\nLog-loss optimal weights:", {n: round(float(wi), 4) for n, wi in zip(names, w)})

    ens_oof = sum(w[i] * cal_oof[names[i]] for i in range(len(names)))
    ens_te = sum(w[i] * cal_te[names[i]] for i in range(len(names)))
    ens_acc = accuracy_score(ym, ens_oof.argmax(1))
    est_score = 100.0 * (ens_acc - 0.40) / 0.60
    print(f"Ensemble (logloss-opt): acc={ens_acc:.5f} (est Datanto={est_score:.2f}) ll={log_loss(ym, ens_oof):.5f}")

    # Also test small TF-IDF boost if it helps accuracy
    best_acc, best_p_te, best_desc = ens_acc, ens_te, "logloss_opt"
    for wt in [0.05, 0.10, 0.15, 0.20]:
        p_oof = (1 - wt) * (0.55 * cal_oof["qwen3_14b"] + 0.30 * cal_oof["bge_m3"] + 0.15 * cal_oof["ruroberta"]) + wt * cal_oof["tfidf"]
        p_te = (1 - wt) * (0.55 * cal_te["qwen3_14b"] + 0.30 * cal_te["bge_m3"] + 0.15 * cal_te["ruroberta"]) + wt * cal_te["tfidf"]
        a = accuracy_score(ym, p_oof.argmax(1))
        print(f"  grid wt_tfidf={wt:.2f}: acc={a:.5f}")
        if a > best_acc:
            best_acc, best_p_te, best_desc = a, p_te, f"grid_wt{wt:.2f}"

    pred = best_p_te.argmax(1).astype(np.int64)
    out_csv = SUBS / f"2026-12-07-candidate-task10_qwen14b_{q_te_filled.sum()}f_ens.csv"
    sub = pd.DataFrame({"id": te["id"], "topic": pred})
    assert list(sub.columns) == list(sam.columns) and len(sub) == len(sam) and sub["id"].equals(sam["id"])
    assert sub["topic"].between(0, 5).all()
    sub.to_csv(out_csv, index=False)
    print(f"\nSAVED VALIDATED ({best_desc}, OOF acc={best_acc:.5f}): {out_csv}")


if __name__ == "__main__":
    main()
