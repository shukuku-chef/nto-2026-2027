"""4-Fold GroupKFold LightGBM Evidence AP@5 Optimizer with Corpus-Wide BGE-M3 Repost Expansion & Multi-Reader Ensembling."""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (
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
        clean = ans.rstrip("0").rstrip(".") if "." in ans else ans
        if clean in t or clean.replace(".", ",") in t:
            return 1.0
        return 0.0
    if fmt == "date":
        if ans in t:
            return 1.0
        try:
            dt = datetime.date.fromisoformat(ans)
            if f"{dt.day:02d}.{dt.month:02d}.{dt.year}" in t or f"{dt.day:02d}.{dt.month:02d}" in t:
                return 1.0
        except Exception:
            pass
    return 0.0


def normalize_answer_for_vote(ans: str, fmt: str) -> str:
    a = str(ans).strip().lower()
    if fmt == "number":
        try:
            v = float(a.replace(",", "."))
            if abs(v - round(v)) < 1e-6:
                return str(int(round(v)))
            return f"{v:.4f}".rstrip("0").rstrip(".")
        except ValueError:
            return a
    return a


def ensemble_answer(preds_list: list[dict[str, dict]], qid: str, fmt: str, weights: list[float] | None = None) -> tuple[str, float]:
    if weights is None:
        weights = [1.0 + 0.05 * (len(preds_list) - i) for i in range(len(preds_list))]
    votes: dict[str, float] = {}
    tot_w = 0.0
    for pm, w in zip(preds_list, weights):
        p = pm[qid]
        a = normalize_answer_for_vote(p["answer"], fmt)
        conf = float(p.get("confidence", 0.5) or 0.5)
        eff_w = w * (0.6 + 0.8 * conf)
        votes[a] = votes.get(a, 0.0) + eff_w
        tot_w += eff_w
    best_ans, best_w = max(votes.items(), key=lambda kv: kv[1])
    agreement = best_w / max(tot_w, 1e-9)
    return best_ans, agreement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cands", type=Path, default=RUNS_DIR / "candidates_hybrid.jsonl.gz")
    parser.add_argument("--index-dir", type=Path, default=RUNS_DIR / "index")
    parser.add_argument("--preds", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "optimized_v2")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_df = load_train()
    test_df = load_test()
    corpus = load_corpus()

    post_ids = corpus["post_id"].values.astype(np.int64)
    date_ints = corpus["date_int"].values.astype(np.int32)
    dates = corpus["date_str"].tolist()
    texts = corpus["text"].fillna("").tolist()
    pid_to_row = {int(pid): i for i, pid in enumerate(post_ids)}

    corpus_embs = np.load(args.index_dir / "dense_bge_m3.npy").astype(np.float32)

    cands_map = {}
    opener = gzip.open if str(args.cands).endswith(".gz") else open
    with opener(args.cands, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                cands_map[rec["qid"]] = rec

    preds_list = []
    for p_path in args.preds:
        pm = {}
        with open(p_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    pm[d["qid"]] = d
        preds_list.append(pm)

    print(f"[Opt] Loaded {len(preds_list)} reader(s). Evaluating raw readers on train:")
    train_qids = [q for q in train_df["qid"].tolist() if all(q in pm for pm in preds_list)]
    test_qids = [q for q in test_df["qid"].tolist() if all(q in pm for pm in preds_list)]
    for i, pm in enumerate(preds_list):
        print(f"--- Reader #{i+1}: {args.preds[i].name} ---")
        evaluate_predictions({q: pm[q] for q in train_qids}, subset=(len(train_qids) < len(train_df)))

    gold_ev_map = {r["qid"]: set(r["gold_evidence"]) for _, r in train_df.iterrows()}
    asked_int_map = dict(zip(train_df["qid"], train_df["asked_int"]))
    asked_int_map.update(dict(zip(test_df["qid"], test_df["asked_int"])))

    def build_features(qids: list[str], with_labels: bool) -> tuple[pd.DataFrame, np.ndarray | None, dict[str, str]]:
        rows = []
        labels = [] if with_labels else None
        ens_answers = {}

        for qid in qids:
            rec = cands_map[qid]
            asked_at = rec["asked_at"]
            asked_int = asked_int_map[qid]
            fmt = rec["answer_format"]

            best_ans, agree = ensemble_answer(preds_list, qid, fmt)
            ens_answers[qid] = best_ans

            # Gather LLM cited post_ids across all readers
            cite_votes: dict[int, int] = {}
            cite_best_rank: dict[int, int] = {}
            for pm in preds_list:
                ev = pm[qid].get("llm_evidence") or pm[qid].get("evidence") or []
                for r_idx, pid in enumerate(ev[:5]):
                    pid = int(pid)
                    if pid in pid_to_row and date_ints[pid_to_row[pid]] <= asked_int:
                        cite_votes[pid] = cite_votes.get(pid, 0) + 1
                        cite_best_rank[pid] = min(cite_best_rank.get(pid, 99), r_idx + 1)

            # Base candidate pool from retrieval
            cand_dict = {c["post_id"]: dict(c) for c in rec["candidates"]}

            # Corpus-wide repost expansion around top-3 LLM-cited posts!
            cited_sorted = sorted(cite_votes.keys(), key=lambda p: (-cite_votes[p], cite_best_rank[p]))[:3]
            cited_rows = [pid_to_row[p] for p in cited_sorted if p in pid_to_row]
            if cited_rows:
                valid_mask = date_ints <= asked_int
                cv = corpus_embs[cited_rows]  # (C, D)
                # Fast dot product against entire 142k corpus
                sims_all = cv @ corpus_embs.T  # (C, N)
                sims_all[:, ~valid_mask] = -1.0
                for ci_idx, cr in enumerate(cited_rows):
                    s_row = sims_all[ci_idx]
                    top_nb = np.argpartition(s_row, -8)[-8:]
                    for nb_row in top_nb:
                        nb_row = int(nb_row)
                        nb_pid = int(post_ids[nb_row])
                        nb_sim = float(s_row[nb_row])
                        if nb_sim < 0.72:
                            continue
                        if nb_pid not in cand_dict:
                            cand_dict[nb_pid] = {
                                "doc_idx": nb_row,
                                "post_id": nb_pid,
                                "date": dates[nb_row],
                                "date_int": int(date_ints[nb_row]),
                                "rrf": 0.0,
                                "dense_orig": 0.0,
                                "dense_dec": 0.0,
                                "dense_sub_max": 0.0,
                                "bm25_orig": 0.0,
                                "bm25_dec": 0.0,
                                "bm25_sub_max": 0.0,
                                "ce_score": -5.0,
                                "rank_score": -5.0,
                                "cos_top1": 0.0,
                                "cos_top3_max": 0.0,
                                "from_repost_exp": 1,
                            }

            cand_list = list(cand_dict.values())
            cand_rows = [pid_to_row[c["post_id"]] for c in cand_list]
            cand_embs = corpus_embs[cand_rows]

            if cited_rows:
                cited_embs = corpus_embs[cited_rows]
                c_to_cited = cand_embs @ cited_embs.T  # (P, C)
                cited_dates = [dates[r] for r in cited_rows]
            else:
                c_to_cited = None
                cited_dates = []

            ce_scores = [c.get("ce_score", 0.0) for c in cand_list]
            ce_max = max(ce_scores) if ce_scores else 0.0
            ce_mean = float(np.mean(ce_scores)) if ce_scores else 0.0
            ce_std = float(np.std(ce_scores)) + 1e-6
            conf_mean = float(np.mean([pm[qid].get("confidence", 0.5) for pm in preds_list]))

            for idx_c, c in enumerate(cand_list):
                pid = c["post_id"]
                r_idx_corp = pid_to_row[pid]
                txt = texts[r_idx_corp]
                d_asked = days_between(c["date"], asked_at)
                if c_to_cited is not None:
                    cos_c_max = float(c_to_cited[idx_c].max())
                    cos_c_1 = float(c_to_cited[idx_c, 0])
                    d_cited_min = min(days_between(c["date"], cd) for cd in cited_dates)
                else:
                    cos_c_max = 0.0
                    cos_c_1 = 0.0
                    d_cited_min = 999

                feat = {
                    "qid": qid,
                    "post_id": pid,
                    "ce_score": c.get("ce_score", -5.0),
                    "ce_diff_max": c.get("ce_score", -5.0) - ce_max,
                    "ce_z": (c.get("ce_score", -5.0) - ce_mean) / ce_std,
                    "rrf": c.get("rrf", 0.0),
                    "dense_orig": c.get("dense_orig", 0.0),
                    "dense_dec": c.get("dense_dec", 0.0),
                    "dense_sub_max": c.get("dense_sub_max", 0.0),
                    "bm25_orig": c.get("bm25_orig", 0.0),
                    "bm25_dec": c.get("bm25_dec", 0.0),
                    "bm25_sub_max": c.get("bm25_sub_max", 0.0),
                    "cos_top1": c.get("cos_top1", 0.0),
                    "cos_top3_max": c.get("cos_top3_max", 0.0),
                    "cos_cited_max": cos_c_max,
                    "cos_cited_1": cos_c_1,
                    "days_to_cited_min": min(d_cited_min, 1000),
                    "is_repost_nb": 1.0 if (cos_c_max >= 0.78 and d_cited_min <= 3) else 0.0,
                    "from_repost_exp": float(c.get("from_repost_exp", 0)),
                    "cite_votes": cite_votes.get(pid, 0) / max(len(preds_list), 1),
                    "cite_best_rank": cite_best_rank.get(pid, 20),
                    "is_cited": 1.0 if pid in cite_votes else 0.0,
                    "days_before_asked": min(d_asked, 1000),
                    "ans_in_text": answer_in_text(best_ans, fmt, txt),
                    "conf_mean": conf_mean,
                    "agree": agree,
                    "text_len": min(len(txt), 4000),
                }
                for fn in FMT_LIST:
                    feat[f"fmt_{fn}"] = 1.0 if fmt == fn else 0.0
                rows.append(feat)
                if labels is not None:
                    labels.append(1 if pid in gold_ev_map.get(qid, set()) else 0)

        df = pd.DataFrame(rows)
        y = np.array(labels, dtype=np.int32) if labels is not None else None
        return df, y, ens_answers

    print("[Opt] Building evidence features with corpus-wide repost expansion...")
    tr_df, tr_y, tr_ans = build_features(train_qids, with_labels=True)
    te_df, _, te_ans = build_features(test_qids, with_labels=False) if test_qids else (None, None, {})

    feat_cols = [c for c in tr_df.columns if c not in ("qid", "post_id")]
    sub_train_df = train_df[train_df["qid"].isin(train_qids)].reset_index(drop=True)
    folds = make_group_folds(sub_train_df, n_splits=4, seed=42)
    q2f = dict(zip(sub_train_df["qid"].tolist(), folds.tolist()))
    tr_folds = tr_df["qid"].map(q2f).values

    oof_p = np.zeros(len(tr_df), dtype=np.float64)
    test_p = np.zeros(len(te_df), dtype=np.float64) if te_df is not None else None

    for fold in range(4):
        tr_m = tr_folds != fold
        va_m = tr_folds == fold
        clf = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=25,
            random_state=42 + fold,
            verbose=-1,
        )
        clf.fit(
            tr_df.loc[tr_m, feat_cols],
            tr_y[tr_m],
            eval_set=[(tr_df.loc[va_m, feat_cols], tr_y[va_m])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_p[va_m] = clf.predict_proba(tr_df.loc[va_m, feat_cols])[:, 1]
        if te_df is not None:
            test_p += clf.predict_proba(te_df[feat_cols])[:, 1] / 4.0

    tr_df["ev_prob"] = oof_p
    tr_ev_map = {qid: grp.sort_values("ev_prob", ascending=False)["post_id"].tolist()[:5] for qid, grp in tr_df.groupby("qid")}
    oof_preds = {
        q: {"answer": tr_ans[q], "evidence": [] if tr_ans[q] == "no_info" else tr_ev_map.get(q, [])}
        for q in train_qids
    }

    print("\n=== AFTER ENSEMBLE + CORPUS-WIDE REPOST LGBM EVIDENCE OPTIMIZER ===")
    sm = evaluate_predictions(oof_preds, subset=(len(train_qids) < len(train_df)))
    write_submission(oof_preds, train_qids, args.out_dir / "oof_predictions.csv")

    if te_df is not None and len(test_qids) == len(test_df):
        te_df["ev_prob"] = test_p
        te_ev_map = {qid: grp.sort_values("ev_prob", ascending=False)["post_id"].tolist()[:5] for qid, grp in te_df.groupby("qid")}
        test_preds = {
            q: {"answer": te_ans[q], "evidence": [] if te_ans[q] == "no_info" else te_ev_map.get(q, [])}
            for q in test_qids
        }
        sub_path = args.out_dir / "test_submission.csv"
        write_submission(test_preds, test_df["qid"].tolist(), sub_path)
        ok = validate_submission_csv(sub_path, is_test=True)
        print(f"[Opt] Saved {sub_path} (valid={ok}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
