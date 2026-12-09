"""Post-processing, 4-fold GroupKFold LightGBM Evidence AP@5 Optimizer, Ensembling & Skip Calibration."""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import re
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (
    DATA_DIR,
    RUNS_DIR,
    evaluate_predictions,
    load_corpus,
    load_test,
    load_train,
    make_group_folds,
    validate_submission_csv,
    write_submission,
)

FMT_LIST = ["number", "yesno", "choice", "status", "date"]


def days_between(d1_str: str, d2_str: str) -> int:
    try:
        d1 = datetime.date.fromisoformat(str(d1_str)[:10])
        d2 = datetime.date.fromisoformat(str(d2_str)[:10])
        return abs((d2 - d1).days)
    except Exception:
        return 999


def answer_in_text(ans: str, fmt: str, text: str) -> float:
    ans = str(ans).strip().lower()
    if not ans or ans in ("no_info", "promised", "postponed", "cancelled", "done", "yes", "no", "skip"):
        return 0.0
    t = text.lower()
    if fmt == "number":
        # Check exact integer/float token or comma variant
        clean = ans.rstrip("0").rstrip(".") if "." in ans else ans
        if clean in t or clean.replace(".", ",") in t:
            return 1.0
        return 0.0
    if fmt == "date":
        if ans in t:
            return 1.0
        # Check DD.MM.YYYY or day number
        try:
            dt = datetime.date.fromisoformat(ans)
            if f"{dt.day:02d}.{dt.month:02d}.{dt.year}" in t or f"{dt.day:02d}.{dt.month:02d}" in t:
                return 1.0
        except Exception:
            pass
    return 0.0


def build_evidence_features(
    cands_map: dict[str, dict],
    preds_list: list[dict[str, dict]],
    text_map: dict[int, str],
    qids: list[str],
    gold_ev_map: dict[str, set[int]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    rows = []
    labels = [] if gold_ev_map is not None else None

    for qid in qids:
        rec = cands_map[qid]
        cands = rec["candidates"]
        if not cands:
            continue
        asked_at = rec["asked_at"]
        fmt = rec["answer_format"]

        # Aggregate LLM citations across all reader models
        cite_votes: dict[int, int] = {}
        cite_best_rank: dict[int, int] = {}
        cited_dates: list[str] = []
        ans_primary = preds_list[0][qid]["answer"]
        conf_mean = float(np.mean([p[qid].get("confidence", 0.5) for p in preds_list]))

        for pm in preds_list:
            ev = pm[qid].get("llm_evidence") or pm[qid].get("evidence") or []
            for r_idx, pid in enumerate(ev[:5]):
                pid = int(pid)
                cite_votes[pid] = cite_votes.get(pid, 0) + 1
                cite_best_rank[pid] = min(cite_best_rank.get(pid, 99), r_idx + 1)

        pid_to_date = {c["post_id"]: c["date"] for c in cands}
        for pid in cite_votes:
            if pid in pid_to_date:
                cited_dates.append(pid_to_date[pid])

        ce_scores = [c["ce_score"] for c in cands]
        ce_max = max(ce_scores)
        ce_std = float(np.std(ce_scores)) + 1e-6
        rrf_max = max(c["rrf"] for c in cands) + 1e-9

        for rank_idx, c in enumerate(cands):
            pid = c["post_id"]
            txt = text_map.get(pid, "")
            d_asked = days_between(c["date"], asked_at)
            d_cited_min = min((days_between(c["date"], cd) for cd in cited_dates), default=999)

            feat = {
                "qid": qid,
                "post_id": pid,
                "rank_idx": rank_idx,
                "ce_score": c["ce_score"],
                "ce_diff_max": c["ce_score"] - ce_max,
                "ce_z": (c["ce_score"] - np.mean(ce_scores)) / ce_std,
                "ce_sub_max": c.get("ce_sub_max", c["ce_score"]),
                "rank_score": c.get("rank_score", c["ce_score"]),
                "rrf": c["rrf"],
                "rrf_ratio": c["rrf"] / rrf_max,
                "dense_orig": c["dense_orig"],
                "dense_dec": c["dense_dec"],
                "dense_sub_max": c["dense_sub_max"],
                "bm25_orig": c["bm25_orig"],
                "bm25_dec": c["bm25_dec"],
                "bm25_sub_max": c["bm25_sub_max"],
                "cos_top1": c.get("cos_top1", 0.0),
                "cos_top3_max": c.get("cos_top3_max", 0.0),
                "days_before_asked": min(d_asked, 1000),
                "cite_votes": cite_votes.get(pid, 0) / max(len(preds_list), 1),
                "cite_best_rank": cite_best_rank.get(pid, 20),
                "is_cited": 1.0 if pid in cite_votes else 0.0,
                "days_to_cited_min": min(d_cited_min, 1000),
                "same_day_as_cited": 1.0 if d_cited_min <= 1 else 0.0,
                "ans_in_text": answer_in_text(ans_primary, fmt, txt),
                "conf_mean": conf_mean,
                "text_len": min(len(txt), 4000),
            }
            for f_name in FMT_LIST:
                feat[f"fmt_{f_name}"] = 1.0 if fmt == f_name else 0.0
            rows.append(feat)
            if labels is not None:
                labels.append(1 if pid in gold_ev_map.get(qid, set()) else 0)

    df = pd.DataFrame(rows)
    y = np.array(labels, dtype=np.int32) if labels is not None else None
    return df, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cands", type=Path, required=True)
    parser.add_argument("--preds", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "optimized")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_train()
    test_df = load_test()
    corpus = load_corpus()
    text_map = dict(zip(corpus["post_id"].values.astype(int), corpus["text"].fillna("").tolist()))

    cands_map = {}
    with gzip.open(args.cands, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cands_map[rec["qid"]] = rec

    preds_list = []
    for p_path in args.preds:
        pm = {}
        with open(p_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                pm[d["qid"]] = d
        preds_list.append(pm)

    print(f"Loaded {len(cands_map)} candidate pools and {len(preds_list)} reader prediction files.")
    print("\n--- Raw Primary Reader Train Score ---")
    evaluate_predictions({q: preds_list[0][q] for q in train_df["qid"].tolist()})

    # Build evidence features for train & test
    gold_ev_map = {r["qid"]: set(r["gold_evidence"]) for _, r in train_df.iterrows()}
    train_qids = train_df["qid"].tolist()
    test_qids = test_df["qid"].tolist()

    tr_feat_df, tr_y = build_evidence_features(cands_map, preds_list, text_map, train_qids, gold_ev_map)
    te_feat_df, _ = build_evidence_features(cands_map, preds_list, text_map, test_qids, None)

    feat_cols = [c for c in tr_feat_df.columns if c not in ("qid", "post_id")]
    folds = make_group_folds(train_df, n_splits=4, seed=42)
    qid_to_fold = dict(zip(train_df["qid"].tolist(), folds.tolist()))
    tr_folds = tr_feat_df["qid"].map(qid_to_fold).values

    oof_ev_scores = np.zeros(len(tr_feat_df), dtype=np.float64)
    test_ev_scores = np.zeros(len(te_feat_df), dtype=np.float64)

    for fold in range(4):
        tr_m = tr_folds != fold
        va_m = tr_folds == fold
        model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=25,
            random_state=42 + fold,
            verbose=-1,
        )
        model.fit(
            tr_feat_df.loc[tr_m, feat_cols],
            tr_y[tr_m],
            eval_set=[(tr_feat_df.loc[va_m, feat_cols], tr_y[va_m])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_ev_scores[va_m] = model.predict_proba(tr_feat_df.loc[va_m, feat_cols])[:, 1]
        test_ev_scores += model.predict_proba(te_feat_df[feat_cols])[:, 1] / 4.0

    tr_feat_df["ev_prob"] = oof_ev_scores
    te_feat_df["ev_prob"] = test_ev_scores

    # Assemble optimized predictions for train & test
    def assemble(feat_df: pd.DataFrame, qids: list[str]) -> dict[str, dict[str, Any]]:
        grouped = {qid: grp.sort_values("ev_prob", ascending=False)["post_id"].tolist()[:5] for qid, grp in feat_df.groupby("qid")}
        out = {}
        for qid in qids:
            # Answer selection: majority vote if >= 2 readers, else primary
            ans_votes: dict[str, float] = {}
            for idx, pm in enumerate(preds_list):
                a = pm[qid]["answer"]
                w = (1.0 + 0.5 * pm[qid].get("confidence", 0.5)) * (1.05 if idx == 0 else 1.0)
                ans_votes[a] = ans_votes.get(a, 0.0) + w
            best_ans = max(ans_votes.items(), key=lambda kv: kv[1])[0]
            ev = [] if best_ans == "no_info" else grouped.get(qid, [])
            out[qid] = {"answer": best_ans, "evidence": ev}
        return out

    oof_preds = assemble(tr_feat_df, train_qids)
    test_preds = assemble(te_feat_df, test_qids)

    print("\n--- After 4-Fold GroupKFold LGBM Evidence Reranker ---")
    sm = evaluate_predictions(oof_preds)

    write_submission(oof_preds, train_qids, args.out_dir / "oof_predictions.csv")
    sub_path = args.out_dir / "test_submission.csv"
    write_submission(test_preds, test_qids, sub_path)
    ok = validate_submission_csv(sub_path, is_test=True)
    print(f"Saved {sub_path} (valid={ok})")
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(sm, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
