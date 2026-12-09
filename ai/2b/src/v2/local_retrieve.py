"""Fast local hybrid multi-query retrieval (lemmatized BM25 + Ollama BGE-M3 dense)."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm import tqdm

from common import FastLemmatizer, RUNS_DIR, date_to_int, load_corpus, load_test, load_train

OLLAMA_URL = "http://127.0.0.1:11434/api/embed"


def ollama_embed_all(texts: list[str], model: str = "bge-m3", batch_size: int = 64) -> np.ndarray:
    out = []
    for s in tqdm(range(0, len(texts), batch_size), desc="Embed queries"):
        batch = texts[s : s + batch_size]
        payload = json.dumps({"model": model, "input": batch, "truncate": True}).encode("utf-8")
        req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        arr = np.asarray(data["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        out.append((arr / np.clip(norms, 1e-9, None)).astype(np.float32))
    return np.vstack(out)


def bm25_search(mat, vocab, lem, query_text: str, valid_mask: np.ndarray, topk: int = 50):
    toks = lem.tokenize(query_text)
    if not toks:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    c = Counter(toks)
    cols = [vocab[t] for t in c if t in vocab]
    vals = [float(c[t]) for t in c if t in vocab]
    if not cols:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    qv = sp.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.zeros(len(cols), dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(1, mat.shape[1]),
    )
    sc = (mat @ qv.T).toarray().ravel()
    sc = np.where(valid_mask, sc, -1e9)
    k = min(topk, int(valid_mask.sum()))
    if k <= 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    idx = np.argpartition(sc, -k)[-k:]
    idx = idx[np.argsort(-sc[idx])]
    keep = sc[idx] > 0
    return idx[keep].astype(np.int32), sc[idx[keep]].astype(np.float32)


def ap5(ev, G):
    G = set(G)
    if not G:
        return 1.0
    hit, s = 0, 0.0
    for k, x in enumerate(ev[:5], 1):
        if x in G:
            hit += 1
            s += hit / k
    return s / min(len(G), 5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", type=Path, default=RUNS_DIR / "index")
    parser.add_argument("--expanded", type=Path, default=RUNS_DIR / "expanded_queries.jsonl")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "candidates_hybrid.jsonl.gz")
    parser.add_argument("--top-pool", type=int, default=40)
    args = parser.parse_args()

    t0 = time.time()
    corpus = load_corpus()
    post_ids = corpus["post_id"].values.astype(np.int64)
    date_ints = corpus["date_int"].values.astype(np.int32)
    dates = corpus["date_str"].tolist()
    channels = corpus["channel"].fillna("").tolist()

    bm25_mat = sp.load_npz(args.index_dir / "bm25_csr.npz")
    bm25_meta = pickle.load(open(args.index_dir / "bm25_vocab.pkl", "rb"))
    bm25_vocab = bm25_meta["vocab"]
    lem = FastLemmatizer()
    lem._cache = bm25_meta["lemma_cache"]

    corpus_embs = np.load(args.index_dir / "dense_bge_m3.npy").astype(np.float32)
    print(f"[Retrieve] Loaded corpus embeddings {corpus_embs.shape} in {time.time() - t0:.1f}s")

    train_df = load_train()
    test_df = load_test()
    all_df = pd.concat([
        train_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="train"),
        test_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="test"),
    ], ignore_index=True)
    gold_ev_map = {r["qid"]: set(r["gold_evidence"]) for _, r in train_df.iterrows()}

    exp_map = {}
    if args.expanded.exists():
        with open(args.expanded, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    exp_map[d["qid"]] = d
        print(f"[Retrieve] Loaded {len(exp_map)} expanded queries.")
    else:
        print("[Retrieve] No expanded_queries.jsonl found, using original questions only.")

    # Collect unique query strings to embed
    q_texts = []
    q_to_idx = {}

    def reg_q(s: str) -> int:
        s = str(s).strip()
        if s not in q_to_idx:
            q_to_idx[s] = len(q_texts)
            q_texts.append(s)
        return q_to_idx[s]

    q_meta = []
    for _, row in all_df.iterrows():
        qid = row["qid"]
        orig_q = str(row["question"])
        exp = exp_map.get(qid, {"decoded": orig_q, "queries": [orig_q]})
        decoded = exp.get("decoded") or orig_q
        sub_qs = exp.get("queries") or [orig_q]
        opts_str = ""
        if pd.notna(row.get("options")) and str(row["options"]).strip():
            opts_str = " " + str(row["options"])
        q_meta.append({
            "qid": qid,
            "split": row["split"],
            "asked_at": row["asked_at"],
            "asked_int": date_to_int(row["asked_at"]),
            "answer_format": row["answer_format"],
            "orig_q": orig_q,
            "decoded": decoded,
            "sub_qs": sub_qs,
            "orig_idx": reg_q(orig_q + opts_str),
            "dec_idx": reg_q(decoded + opts_str),
            "sub_idxs": [reg_q(sq) for sq in sub_qs],
        })

    q_embs = ollama_embed_all(q_texts, model="bge-m3", batch_size=64)

    # Batch dense matrix multiplication in chunks of 64 queries for BLAS speed
    print("[Retrieve] Computing dense top-60 for all unique queries...")
    t_mm = time.time()
    # We'll compute sims per question so we can apply date mask cleanly
    r1, r5, r16, r40, tot = 0, 0, 0, 0, 0
    r2_hits, r2_tot = 0, 0
    ap5_vals = []
    out_records = []

    for qm in tqdm(q_meta, desc="Hybrid retrieve"):
        valid_mask = date_ints <= qm["asked_int"]
        q_idxs = [qm["orig_idx"], qm["dec_idx"]] + qm["sub_idxs"]
        qv = q_embs[q_idxs]  # (M, D)
        sims = qv @ corpus_embs.T  # (M, N)
        sims[:, ~valid_mask] = -1e4

        rrf = {}
        bm25_orig, bm25_dec, bm25_sub_max = {}, {}, {}
        guaranteed = set()

        def add_rrf(di: int, rank: int, w: float):
            rrf[di] = rrf.get(di, 0.0) + w / (60.0 + rank + 1.0)

        # Dense orig, decoded, sub_qs
        weights = [1.2, 1.5] + [1.2 / max(1.0, len(qm["sub_idxs"]) ** 0.5)] * len(qm["sub_idxs"])
        g_limits = [6, 8] + [5] * len(qm["sub_idxs"])
        for mi in range(len(q_idxs)):
            row_s = sims[mi]
            top_i = np.argpartition(row_s, -60)[-60:]
            top_i = top_i[np.argsort(-row_s[top_i])]
            for r, di in enumerate(top_i):
                di = int(di)
                add_rrf(di, r, weights[mi])
                if r < g_limits[mi]:
                    guaranteed.add(di)

        # BM25 orig, decoded, sub_qs
        for b_idx_list, b_w, b_g, b_dict in [
            (bm25_search(bm25_mat, bm25_vocab, lem, qm["orig_q"], valid_mask, 50), 0.9, 4, bm25_orig),
            (bm25_search(bm25_mat, bm25_vocab, lem, qm["decoded"], valid_mask, 50), 1.1, 5, bm25_dec),
        ]:
            for r, (di, sc) in enumerate(zip(*b_idx_list)):
                di = int(di)
                add_rrf(di, r, b_w)
                b_dict[di] = float(sc)
                if r < b_g:
                    guaranteed.add(di)

        for sq in qm["sub_qs"]:
            b_i, b_s = bm25_search(bm25_mat, bm25_vocab, lem, sq, valid_mask, 40)
            for r, (di, sc) in enumerate(zip(b_i, b_s)):
                di = int(di)
                add_rrf(di, r, 0.9 / max(1.0, len(qm["sub_qs"]) ** 0.5))
                bm25_sub_max[di] = max(bm25_sub_max.get(di, 0.0), float(sc))
                if r < 3:
                    guaranteed.add(di)

        # Rank all candidates by combined score (dense + RRF)
        all_dis = list(rrf.keys())
        # Compute hybrid rank score
        pool_scores = []
        for di in all_dis:
            d_o = float(sims[0, di])
            d_d = float(sims[1, di])
            d_sm = float(sims[2:, di].max()) if sims.shape[0] > 2 else d_d
            # Combined dense + RRF score
            comb = 0.45 * d_d + 0.25 * d_o + 0.30 * d_sm + 4.0 * rrf[di]
            pool_scores.append((comb, di))
        pool_scores.sort(key=lambda x: -x[0])

        # Take top_pool ensuring guaranteed items are covered
        pool_dis = [di for _, di in pool_scores[:args.top_pool]]
        pool_set = set(pool_dis)
        for g in sorted(guaranteed, key=lambda d: -rrf[d]):
            if g not in pool_set and len(pool_dis) < args.top_pool + 8:
                pool_dis.append(g)
                pool_set.add(g)
        pool_dis = pool_dis[:args.top_pool]

        # Doc-doc cosine for repost detection
        pe = corpus_embs[pool_dis]
        dd = pe @ pe.T

        cands = []
        for pi, di in enumerate(pool_dis):
            sub_s = sims[2:, di] if sims.shape[0] > 2 else np.array([sims[1, di]])
            d_o = float(sims[0, di])
            d_d = float(sims[1, di])
            d_sm = float(sub_s.max())
            comb = 0.45 * d_d + 0.25 * d_o + 0.30 * d_sm + 4.0 * rrf[di]
            cands.append({
                "doc_idx": int(di),
                "post_id": int(post_ids[di]),
                "date": dates[di],
                "date_int": int(date_ints[di]),
                "channel": channels[di],
                "rrf": round(float(rrf[di]), 5),
                "dense_orig": round(d_o, 5),
                "dense_dec": round(d_d, 5),
                "dense_sub_max": round(d_sm, 5),
                "dense_sub_k": int(sub_s.argmax()),
                "bm25_orig": round(float(bm25_orig.get(di, 0.0)), 4),
                "bm25_dec": round(float(bm25_dec.get(di, 0.0)), 4),
                "bm25_sub_max": round(float(bm25_sub_max.get(di, 0.0)), 4),
                "ce_score": round(comb, 5),
                "rank_score": round(comb, 5),
                "cos_top1": round(float(dd[pi, 0]), 4),
                "cos_top3_max": round(float(dd[pi, :min(3, len(pool_dis))].max()), 4),
            })

        if qm["split"] == "train":
            gold = gold_ev_map.get(qm["qid"], set())
            if gold:
                tot += 1
                pids = [c["post_id"] for c in cands]
                if pids[0] in gold: r1 += 1
                if set(pids[:5]) & gold: r5 += 1
                if set(pids[:16]) & gold: r16 += 1
                if set(pids) & gold: r40 += 1
                ap5_vals.append(ap5(pids[:5], gold))
                if len(gold) >= 2:
                    r2_tot += 1
                    if len(set(pids) & gold) >= 2:
                        r2_hits += 1

        out_records.append({
            "qid": qm["qid"],
            "split": qm["split"],
            "asked_at": qm["asked_at"],
            "answer_format": qm["answer_format"],
            "orig_q": qm["orig_q"],
            "decoded": qm["decoded"],
            "sub_qs": qm["sub_qs"],
            "candidates": cands,
        })

    print(
        f"\n[Retrieve] Hybrid BM25+BGE-M3 (n={tot}) in {time.time() - t_mm:.1f}s:\n"
        f"  R@1={100*r1/tot:.2f}%  R@5={100*r5/tot:.2f}%  R@16={100*r16/tot:.2f}%  R@40={100*r40/tot:.2f}%\n"
        f"  Multi-gold (>=2 in top40): {r2_hits}/{r2_tot} ({100*r2_hits/max(r2_tot,1):.2f}%)\n"
        f"  Mean AP@5: {100*np.mean(ap5_vals):.2f}%"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Retrieve] Saved {len(out_records)} records to {args.out}")


if __name__ == "__main__":
    main()
