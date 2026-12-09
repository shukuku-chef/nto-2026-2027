"""Blend Qwen3-14B 3-prompt ad logits with the 91.80 Datanto incumbent for Task 09."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/ig/nto-2026-2027")
DATA = ROOT / "data-analysis/09-ad-posts/data"
SUBS = ROOT / "data-analysis/09-ad-posts/submissions"
OUT_DIR = ROOT / "runs/ad_colab/outputs"


def norm_rank(x):
    return (rankdata(x) - 0.5) / len(x)


def zscore(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def main():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    inc = pd.read_csv(SUBS / "2026-12-04-datanto-91.80-task_09_full_answers_blend.csv")
    assert inc["id"].equals(te["id"])

    npz_path = OUT_DIR / "task09_qwen3_14b_all.npz"
    if not npz_path.exists():
        npz_path = OUT_DIR / "task09_qwen3_14b_test.npz"
    d = np.load(npz_path, allow_pickle=False)
    assert np.array_equal(d["test_ids"], te["id"].to_numpy())

    p1, p2, p3 = d["te_p1"], d["te_p2"], d["te_p3"]
    print(f"Loaded {npz_path.name}: p1=[{p1.min():.2f},{p1.max():.2f}] p2=[{p2.min():.2f},{p2.max():.2f}] p3=[{p3.min():.2f},{p3.max():.2f}]")
    if "tr_p1" in d:
        print(f"Train marked-vs-unmarked AUC (Qwen3-14B p1): {roc_auc_score(tr['is_ad'], d['tr_p1']):.5f}")

    qwen_logit = (zscore(p1) + zscore(p2) + zscore(p3)) / 3.0
    inc_prob = np.clip(inc["is_ad"].to_numpy(dtype=np.float64), 1e-6, 1 - 1e-6)
    inc_logit = zscore(logit(inc_prob))

    print("Corr(qwen_logit, inc_logit):", np.corrcoef(qwen_logit, inc_logit)[0, 1])
    print("Spearman(qwen_logit, inc_prob):", np.corrcoef(norm_rank(qwen_logit), norm_rank(inc_prob))[0, 1])

    # Produce both logit-space and rank-space blends (Qwen3-14B is 3.5x larger than the 4B reader in 91.80!)
    # 55% Qwen3-14B + 45% incumbent (which already has channel/URL/PU + 4B reader)
    blend_logit = expit(0.55 * qwen_logit + 0.45 * inc_logit)
    blend_rank = 0.55 * norm_rank(qwen_logit) + 0.45 * norm_rank(inc_prob)
    blend_hybrid = 0.5 * blend_logit + 0.5 * blend_rank

    # Exact normalized matches to train[is_ad == 1] (confirmed marked ads!) are guaranteed positive
    import re
    norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()
    tr_pos = set(tr.loc[tr["is_ad"] == 1, "text"].map(norm))
    exact_pos = te["text"].map(norm).isin(tr_pos).to_numpy()
    print(f"Pinning {exact_pos.sum()} exact train[is_ad==1] matches to top rank")
    blend_hybrid = np.where(exact_pos, 0.999 + 0.0009 * blend_hybrid, blend_hybrid * 0.998)

    out_csv = SUBS / "2026-12-06-candidate-task09_qwen3_14b_blend.csv"
    pd.DataFrame({"id": te["id"], "is_ad": blend_hybrid}).to_csv(out_csv, index=False)
    print("Wrote:", out_csv)

    # Also save pure Qwen3-14B for comparison
    out_pure = SUBS / "2026-12-06-candidate-task09_qwen3_14b_pure.csv"
    pd.DataFrame({"id": te["id"], "is_ad": expit(qwen_logit)}).to_csv(out_pure, index=False)
    print("Wrote:", out_pure)


if __name__ == "__main__":
    main()
