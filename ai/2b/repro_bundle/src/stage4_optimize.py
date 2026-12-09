import os
"""Colab Stage 4: Disagreement Arbiter (Qwen3-14B thinking) + 4-Fold GroupKFold LGBM Evidence AP@5 Optimizer + Repost Expansion."""
import argparse
import ast
import datetime
import gzip
import json
import operator
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = Path(os.environ.get("NTO_DATA_DIR", "./data"))
WORK_DIR = Path(os.environ.get("NTO_WORK_DIR", "./work"))
FMT_LIST = ["number", "yesno", "choice", "status", "date"]


def date_to_int(s: str) -> int:
    s = str(s)[:10]
    return int(s[:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])


def days_between(d1_str: str, d2_str: str) -> int:
    try:
        return abs((datetime.date.fromisoformat(str(d2_str)[:10]) - datetime.date.fromisoformat(str(d1_str)[:10])).days)
    except Exception:
        return 999


def answer_in_text(ans: str, fmt: str, text: str) -> float:
    ans = str(ans).strip().lower()
    if not ans or ans in ("no_info", "promised", "postponed", "cancelled", "done", "yes", "no", "skip"):
        return 0.0
    t = text.lower()
    if fmt == "number":
        clean = ans.rstrip("0").rstrip(".") if "." in ans else ans
        return 1.0 if (clean in t or clean.replace(".", ",") in t) else 0.0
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


def norm_vote(ans: str, fmt: str) -> str:
    a = str(ans).strip().lower()
    if fmt == "number":
        try:
            v = float(a.replace(",", "."))
            return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.4f}".rstrip("0").rstrip(".")
        except ValueError:
            return a
    return a


def ensemble_answer(preds_list, qid, fmt, weights=None):
    if weights is None:
        weights = [1.0 + 0.05 * (len(preds_list) - i) for i in range(len(preds_list))]
    votes = {}
    tot_w = 0.0
    for pm, w in zip(preds_list, weights):
        p = pm[qid]
        a = norm_vote(p["answer"], fmt)
        conf = float(p.get("confidence", 0.5) or 0.5)
        ew = w * (0.6 + 0.8 * conf)
        votes[a] = votes.get(a, 0.0) + ew
        tot_w += ew
    best_a, best_w = max(votes.items(), key=lambda kv: kv[1])
    return best_a, best_w / max(tot_w, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--cands", type=Path, default=None)
    ap.add_argument("--out-prefix", default="final_v2")
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, str(DATA_DIR))
    import score as official_score
    import submission as official_submission

    train_df = pd.read_csv(DATA_DIR / "train.csv").merge(pd.read_csv(DATA_DIR / "train_groups.csv"), on="qid")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
    corpus["date_str"] = corpus["date"].astype(str).str.slice(0, 10)
    post_ids = corpus["post_id"].values.astype(np.int64)
    date_ints = corpus["date_str"].map(date_to_int).values.astype(np.int32)
    dates = corpus["date_str"].tolist()
    texts = corpus["text"].fillna("").tolist()
    pid_to_row = {int(pid): i for i, pid in enumerate(post_ids)}

    idx_dir = args.index_dir or WORK_DIR
    corpus_embs = np.load(idx_dir / "dense_bge_m3.npy").astype(np.float32)

    cands_map = {}
    cand_p = args.cands or (WORK_DIR / "candidates_reranked.jsonl.gz" if (WORK_DIR / "candidates_reranked.jsonl.gz").exists() else WORK_DIR / "candidates_reranked.jsonl")
    open_fn = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if str(cand_p).endswith(".gz") else (lambda p: open(p, "r", encoding="utf-8"))
    with open_fn(cand_p) as f:
        for line in f:
            rec = json.loads(line)
            cands_map[rec["qid"]] = rec

    preds_list = []
    for p_str in args.preds:
        pm = {}
        with open(p_str, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    pm[d["qid"]] = d
        preds_list.append(pm)

    gold_ev_map = {
        r["qid"]: {int(x) for x in str(r["evidence"]).split()} if pd.notna(r["evidence"]) else set()
        for _, r in train_df.iterrows()
    }
    asked_int_map = {r["qid"]: date_to_int(r["asked_at"]) for _, r in train_df.iterrows()}
    asked_int_map.update({r["qid"]: date_to_int(r["asked_at"]) for _, r in test_df.iterrows()})

    def build_features(qids, with_labels):
        rows, labels, ens_ans = [], ([] if with_labels else None), {}
        for qid in qids:
            rec = cands_map[qid]
            asked_at, asked_int, fmt = rec["asked_at"], asked_int_map[qid], rec["answer_format"]
            best_a, agree = ensemble_answer(preds_list, qid, fmt)
            ens_ans[qid] = best_a

            cite_votes, cite_rank = {}, {}
            for pm in preds_list:
                ev = pm[qid].get("llm_evidence") or pm[qid].get("evidence") or []
                for ri, pid in enumerate(ev[:5]):
                    pid = int(pid)
                    if pid in pid_to_row and date_ints[pid_to_row[pid]] <= asked_int:
                        cite_votes[pid] = cite_votes.get(pid, 0) + 1
                        cite_rank[pid] = min(cite_rank.get(pid, 99), ri + 1)

            cand_dict = {c["post_id"]: dict(c) for c in rec["candidates"]}

            # Corpus-wide BGE-M3 repost expansion around top-4 LLM-cited + top-2 CE posts
            cited_sorted = sorted(cite_votes.keys(), key=lambda p: (-cite_votes[p], cite_rank[p]))[:4]
            for c in rec["candidates"][:2]:
                if c["post_id"] not in cited_sorted:
                    cited_sorted.append(c["post_id"])
            cited_rows = [pid_to_row[p] for p in cited_sorted if p in pid_to_row]
            if cited_rows:
                valid_mask = date_ints <= asked_int
                sims_all = corpus_embs[cited_rows] @ corpus_embs.T
                sims_all[:, ~valid_mask] = -1.0
                for ci_idx in range(len(cited_rows)):
                    s_row = sims_all[ci_idx]
                    top_nb = np.argpartition(s_row, -10)[-10:]
                    for nb_row in top_nb:
                        nb_row = int(nb_row)
                        nb_sim = float(s_row[nb_row])
                        if nb_sim < 0.72:
                            continue
                        nb_pid = int(post_ids[nb_row])
                        if nb_pid not in cand_dict:
                            cand_dict[nb_pid] = {
                                "doc_idx": nb_row, "post_id": nb_pid, "date": dates[nb_row],
                                "date_int": int(date_ints[nb_row]), "rrf": 0.0,
                                "dense_orig": 0.0, "dense_dec": 0.0, "dense_sub_max": 0.0,
                                "bm25_orig": 0.0, "bm25_dec": 0.0, "bm25_sub_max": 0.0,
                                "ce_score": -5.0, "ce_sub_max": -5.0, "rank_score": -5.0,
                                "cos_top1": 0.0, "cos_top3_max": 0.0, "from_repost_exp": 1,
                            }

            cand_list = list(cand_dict.values())
            cand_rows = [pid_to_row[c["post_id"]] for c in cand_list]
            cand_embs = corpus_embs[cand_rows]
            if cited_rows:
                c_to_cited = cand_embs @ corpus_embs[cited_rows].T
                cited_dates = [dates[r] for r in cited_rows]
            else:
                c_to_cited, cited_dates = None, []

            ce_sc = [c.get("ce_score", -5.0) for c in cand_list]
            ce_max, ce_mean, ce_std = max(ce_sc), float(np.mean(ce_sc)), float(np.std(ce_sc)) + 1e-6
            conf_mean = float(np.mean([pm[qid].get("confidence", 0.5) for pm in preds_list]))

            # Temporal ranks among top-15 CE candidates (crucial for status/yesno latest & date earliest!)
            top15_pids = {c["post_id"] for c in sorted(cand_list, key=lambda x: -x.get("ce_score", -5.0))[:15]}
            top15_dates_asc = sorted(c["date_int"] for c in cand_list if c["post_id"] in top15_pids)
            top15_min_d = top15_dates_asc[0] if top15_dates_asc else 0
            top15_max_d = top15_dates_asc[-1] if top15_dates_asc else 0
            q_low = str(rec.get("orig_q", "")).lower()
            is_first_q = 1.0 if any(w in q_low for w in ("впервые", "первый раз", "сначала", "самый ранн")) else 0.0
            is_latest_q = 1.0 if any(w in q_low for w in ("сейчас", "уже", "последн", "теперь", "итог", "статус")) else 0.0

            for ic, c in enumerate(cand_list):
                pid = c["post_id"]
                txt = texts[pid_to_row[pid]]
                if c_to_cited is not None:
                    cos_cm = float(c_to_cited[ic].max())
                    cos_c1 = float(c_to_cited[ic, 0])
                    d_cmin = min(days_between(c["date"], cd) for cd in cited_dates)
                else:
                    cos_cm, cos_c1, d_cmin = 0.0, 0.0, 999

                feat = {
                    "qid": qid, "post_id": pid,
                    "ce_score": c.get("ce_score", -5.0),
                    "ce_diff_max": c.get("ce_score", -5.0) - ce_max,
                    "ce_z": (c.get("ce_score", -5.0) - ce_mean) / ce_std,
                    "ce_sub_max": c.get("ce_sub_max", c.get("ce_score", -5.0)),
                    "rank_score": c.get("rank_score", c.get("ce_score", -5.0)),
                    "rrf": c.get("rrf", 0.0),
                    "dense_orig": c.get("dense_orig", 0.0),
                    "dense_dec": c.get("dense_dec", 0.0),
                    "dense_sub_max": c.get("dense_sub_max", 0.0),
                    "bm25_orig": c.get("bm25_orig", 0.0),
                    "bm25_dec": c.get("bm25_dec", 0.0),
                    "bm25_sub_max": c.get("bm25_sub_max", 0.0),
                    "cos_top1": c.get("cos_top1", 0.0),
                    "cos_top3_max": c.get("cos_top3_max", 0.0),
                    "cos_cited_max": cos_cm, "cos_cited_1": cos_c1,
                    "days_to_cited_min": min(d_cmin, 1000),
                    "is_repost_nb": 1.0 if (cos_cm >= 0.78 and d_cmin <= 3) else 0.0,
                    "from_repost_exp": float(c.get("from_repost_exp", 0)),
                    "cite_votes": cite_votes.get(pid, 0) / max(len(preds_list), 1),
                    "cite_best_rank": cite_rank.get(pid, 20),
                    "is_cited": 1.0 if pid in cite_votes else 0.0,
                    "days_before_asked": min(days_between(c["date"], asked_at), 1000),
                    "days_from_top15_newest": min(days_between(c["date"], str(top15_max_d)[:4] + "-" + str(top15_max_d)[4:6] + "-" + str(top15_max_d)[6:8]), 1000) if top15_max_d else 999,
                    "days_from_top15_oldest": min(days_between(c["date"], str(top15_min_d)[:4] + "-" + str(top15_min_d)[4:6] + "-" + str(top15_min_d)[6:8]), 1000) if top15_min_d else 999,
                    "is_first_q": is_first_q,
                    "is_latest_q": is_latest_q,
                    "ans_in_text": answer_in_text(best_a, fmt, txt),
                    "conf_mean": conf_mean, "agree": agree,
                    "text_len": min(len(txt), 4000),
                }
                for fn in FMT_LIST:
                    feat[f"fmt_{fn}"] = 1.0 if fmt == fn else 0.0
                rows.append(feat)
                if labels is not None:
                    labels.append(1 if pid in gold_ev_map[qid] else 0)
        return pd.DataFrame(rows), (np.array(labels, dtype=np.int32) if labels is not None else None), ens_ans

    train_qids = train_df["qid"].tolist()
    test_qids = test_df["qid"].tolist()
    tr_df, tr_y, tr_ans = build_features(train_qids, True)
    te_df, _, te_ans = build_features(test_qids, False)

    feat_cols = [c for c in tr_df.columns if c not in ("qid", "post_id")]
    n_splits = 5
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    strat = (train_df["level"].astype(str) + "_" + train_df["answer_format"].astype(str)).values
    folds = np.zeros(len(train_df), dtype=int)
    for f, (_, vi) in enumerate(sgkf.split(train_df, strat, groups=train_df["group"].values)):
        folds[vi] = f
    q2f = dict(zip(train_qids, folds.tolist()))
    tr_folds = tr_df["qid"].map(q2f).values

    oof_p = np.zeros(len(tr_df), dtype=np.float64)
    test_p = np.zeros(len(te_df), dtype=np.float64)
    oof_r = np.zeros(len(tr_df), dtype=np.float64)
    test_r = np.zeros(len(te_df), dtype=np.float64)

    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    for f in range(n_splits):
        tm, vm = tr_folds != f, tr_folds == f
        clf = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.025, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, min_child_samples=25,
            reg_alpha=0.5, reg_lambda=1.0, random_state=42 + f, verbose=-1,
        )
        clf.fit(tr_df.loc[tm, feat_cols], tr_y[tm], eval_set=[(tr_df.loc[vm, feat_cols], tr_y[vm])], callbacks=[lgb.early_stopping(45, verbose=False)])
        oof_p[vm] = clf.predict_proba(tr_df.loc[vm, feat_cols])[:, 1]
        test_p += clf.predict_proba(te_df[feat_cols])[:, 1] / n_splits

        # LambdaRank directly optimizes top-5 ranking (NDCG@5 / AP@5)
        tr_sub = tr_df.loc[tm]
        va_sub = tr_df.loc[vm]
        tr_grp = tr_sub.groupby("qid", sort=False).size().values
        va_grp = va_sub.groupby("qid", sort=False).size().values
        rk = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[5],
            n_estimators=600, learning_rate=0.025, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, min_child_samples=25,
            reg_alpha=0.5, reg_lambda=1.0, random_state=142 + f, verbose=-1,
        )
        rk.fit(tr_sub[feat_cols], tr_y[tm], group=tr_grp, eval_set=[(va_sub[feat_cols], tr_y[vm])], eval_group=[va_grp], callbacks=[lgb.early_stopping(45, verbose=False)])
        oof_r[vm] = _sigmoid(rk.predict(va_sub[feat_cols]))
        test_r += _sigmoid(rk.predict(te_df[feat_cols])) / n_splits

    tr_df["ev_prob"] = 0.55 * oof_p + 0.45 * oof_r
    te_df["ev_prob"] = 0.55 * test_p + 0.45 * test_r
    tr_ev = {qid: grp.sort_values("ev_prob", ascending=False)["post_id"].tolist()[:5] for qid, grp in tr_df.groupby("qid")}
    te_ev = {qid: grp.sort_values("ev_prob", ascending=False)["post_id"].tolist()[:5] for qid, grp in te_df.groupby("qid")}

    oof_csv = WORK_DIR / f"oof_{args.out_prefix}.csv"
    sub_csv = WORK_DIR / f"sub_{args.out_prefix}.csv"
    pd.DataFrame([
        {"qid": q, "answer": tr_ans[q], "evidence": "" if tr_ans[q] == "no_info" else " ".join(str(x) for x in tr_ev.get(q, []))}
        for q in train_qids
    ]).to_csv(oof_csv, index=False)
    pd.DataFrame([
        {"qid": q, "answer": te_ans[q], "evidence": "" if te_ans[q] == "no_info" else " ".join(str(x) for x in te_ev.get(q, []))}
        for q in test_qids
    ]).to_csv(sub_csv, index=False)

    print(f"\n=== FINAL OPTIMIZED OOF SCORE ({args.out_prefix}) ===", flush=True)
    rows, sm = official_score.run(str(oof_csv), gold=[str(DATA_DIR / "train.csv")])
    official_score.show(sm)
    rc = official_submission.main([str(sub_csv), "--questions", str(DATA_DIR / "test.csv"), "--corpus", str(DATA_DIR / "corpus.parquet")])
    print(f"Saved {sub_csv} (valid rc={rc}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
