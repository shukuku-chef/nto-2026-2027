import os
"""Colab Stage 2: BGE-M3 index + Lemmatized BM25 + Multi-Query Hybrid Retrieval + BGE-Reranker-v2-M3."""
import gzip
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pymorphy3
import scipy.sparse as sp
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path(os.environ.get("NTO_DATA_DIR", "./data"))
WORK_DIR = Path(os.environ.get("NTO_WORK_DIR", "./work"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
MONTH_NAMES_RU = {
    1: "январь", 2: "февраль", 3: "март", 4: "апрель",
    5: "май", 6: "июнь", 7: "июль", 8: "август",
    9: "сентябрь", 10: "октябрь", 11: "ноябрь", 12: "декабрь",
}
RUS_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя",
    "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
    "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой",
    "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем", "всех", "никогда",
    "можно", "при", "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего", "них", "какая",
    "много", "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой",
    "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более",
    "всегда", "конечно", "всю", "между", "это", "который", "которая", "которые",
    "которых", "которого", "которой", "котором", "которую", "ссылка", "имя", "ник",
    "телефон",
}


class FastLemmatizer:
    def __init__(self):
        self._morph = pymorphy3.MorphAnalyzer()
        self._cache = {}

    def lemmatize(self, w: str) -> str:
        w = w.lower().replace("ё", "е")
        if w in self._cache:
            return self._cache[w]
        if w.isdigit() or len(w) <= 2 or not ("а" <= w[0] <= "я"):
            self._cache[w] = w
            return w
        lem = self._morph.parse(w)[0].normal_form.replace("ё", "е")
        self._cache[w] = lem
        return lem

    def tokenize(self, text: str) -> list[str]:
        raw = TOKEN_RE.findall(str(text).lower().replace("ё", "е"))
        out = []
        for w in raw:
            if len(w) == 1 and not w.isdigit():
                continue
            if w in RUS_STOPWORDS:
                continue
            lem = self.lemmatize(w)
            if lem in RUS_STOPWORDS:
                continue
            out.append(lem)
        return out


def date_to_int(s: str) -> int:
    s = str(s)[:10]
    return int(s[:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])


def encode_bge_m3(texts, model, tokenizer, device, max_length=320, batch_size=128):
    n = len(texts)
    order = np.argsort([len(s) for s in texts])
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)
    sorted_texts = [texts[i] for i in order]
    all_embs = None
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            batch = sorted_texts[s : s + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                emb = model(**enc).last_hidden_state[:, 0]
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1).half().cpu().numpy()
            if all_embs is None:
                all_embs = np.empty((n, emb.shape[1]), dtype=np.float16)
            all_embs[s : s + len(batch)] = emb
            if (s // batch_size) % 150 == 0 or s + batch_size >= n:
                done = min(s + batch_size, n)
                el = time.time() - t0
                print(f"  BGE-M3 encoded {done}/{n} ({done/max(el,1e-3):.0f} docs/s, {el:.1f}s)", flush=True)
    return all_embs[inv_order]


def build_bm25(texts, dates, lem: FastLemmatizer, k1=1.5, b=0.75):
    t0 = time.time()
    n_docs = len(texts)
    doc_tfs = []
    df_counts = Counter()
    doc_lens = np.zeros(n_docs, dtype=np.float32)
    for i, (txt, dstr) in enumerate(zip(texts, dates)):
        toks = lem.tokenize(txt)
        toks.append(dstr[:4])
        toks.append(MONTH_NAMES_RU[int(dstr[5:7])])
        c = Counter(toks)
        doc_tfs.append(c)
        doc_lens[i] = len(toks)
        for t in c:
            df_counts[t] += 1
    vocab = {t: idx for idx, t in enumerate(term for term, df in df_counts.items() if df >= 2)}
    n_vocab = len(vocab)
    avgdl = float(doc_lens.mean())
    idf = np.zeros(n_vocab, dtype=np.float32)
    for t, idx in vocab.items():
        df = df_counts[t]
        idf[idx] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
    rows, cols, vals = [], [], []
    for i, c in enumerate(doc_tfs):
        denom = k1 * (1.0 - b + b * doc_lens[i] / avgdl)
        for t, tf in c.items():
            idx = vocab.get(t)
            if idx is not None:
                rows.append(i)
                cols.append(idx)
                vals.append(idf[idx] * (tf * (k1 + 1.0)) / (tf + denom))
    mat = sp.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_docs, n_vocab),
        dtype=np.float32,
    )
    print(f"[BM25] Built CSR {mat.shape} in {time.time() - t0:.1f}s", flush=True)
    return mat, vocab


def bm25_search(mat, vocab, lem, q_text: str, valid_mask: np.ndarray, topk: int = 50):
    toks = lem.tokenize(q_text)
    if not toks:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    c = Counter(toks)
    cols = [vocab[t] for t in c if t in vocab]
    vals = [float(c[t]) for t in c if t in vocab]
    if not cols:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    qv = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.zeros(len(cols), dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(1, mat.shape[1]))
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


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
    corpus["date_str"] = corpus["date"].astype(str).str.slice(0, 10)
    date_ints = corpus["date_str"].map(date_to_int).values.astype(np.int32)
    post_ids = corpus["post_id"].values.astype(np.int64)
    texts = corpus["text"].fillna("").tolist()
    dates = corpus["date_str"].tolist()
    channels = corpus["channel"].fillna("").tolist()

    # 1. Dense BGE-M3 corpus embeddings (cached if already built)
    emb_path = WORK_DIR / "dense_bge_m3.npy"
    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    bge_mod = AutoModel.from_pretrained("BAAI/bge-m3", torch_dtype=torch.float16).to(device)
    bge_mod.eval()
    if emb_path.exists():
        corpus_embs = np.load(emb_path)
        print(f"[Stage2] Loaded cached {emb_path} {corpus_embs.shape}", flush=True)
    else:
        corp_inputs = [f"[{d}] {t[:1200]}" for d, t in zip(dates, texts)]
        corpus_embs = encode_bge_m3(corp_inputs, bge_mod, bge_tok, device, max_length=320, batch_size=128)
        np.save(emb_path, corpus_embs)

    # 2. Load questions + expanded queries
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    all_df = pd.concat([
        train_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="train"),
        test_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="test"),
    ], ignore_index=True)
    gold_ev_map = {
        r["qid"]: {int(x) for x in str(r["evidence"]).split()} if pd.notna(r["evidence"]) else set()
        for _, r in train_df.iterrows()
    }
    exp_map = {}
    with open(WORK_DIR / "expanded_queries.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                exp_map[d["qid"]] = d

    q_texts, q_to_idx = [], {}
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
        opts_str = f" {row['options']}" if pd.notna(row.get("options")) and str(row["options"]).strip() else ""
        q_meta.append({
            "qid": qid, "split": row["split"], "asked_at": row["asked_at"],
            "asked_int": date_to_int(row["asked_at"]), "answer_format": row["answer_format"],
            "orig_q": orig_q, "decoded": decoded, "sub_qs": sub_qs,
            "orig_idx": reg_q(orig_q + opts_str), "dec_idx": reg_q(decoded + opts_str),
            "sub_idxs": [reg_q(sq) for sq in sub_qs],
        })

    q_embs = encode_bge_m3(q_texts, bge_mod, bge_tok, device, max_length=256, batch_size=128)
    del bge_mod, bge_tok
    torch.cuda.empty_cache()

    # 3. BM25 + GPU Hybrid Retrieval
    lem = FastLemmatizer()
    bm25_mat, bm25_vocab = build_bm25(texts, dates, lem)

    corpus_gpu = torch.from_numpy(corpus_embs).to(device)
    candidates_per_q = []
    rec1, rec2, tot1, tot2 = 0, 0, 0, 0

    for qm in q_meta:
        valid_mask = date_ints <= qm["asked_int"]
        valid_gpu = torch.from_numpy(valid_mask).to(device)
        q_idxs = [qm["orig_idx"], qm["dec_idx"]] + qm["sub_idxs"]
        qv = torch.from_numpy(q_embs[q_idxs]).to(device)
        with torch.inference_mode():
            sims = torch.matmul(qv, corpus_gpu.T)
            sims = sims.masked_fill(~valid_gpu.unsqueeze(0), -1e4)
            top_v, top_i = torch.topk(sims, k=60, dim=1)
            top_v = top_v.float().cpu().numpy()
            top_i = top_i.cpu().numpy()

        rrf, bm25_o, bm25_d, bm25_sm = {}, {}, {}, {}
        guaranteed = set()
        def add_rrf(di, r, w):
            rrf[di] = rrf.get(di, 0.0) + w / (60.0 + r + 1.0)

        d_ws = [1.2, 1.5] + [1.2 / max(1.0, len(qm["sub_idxs"]) ** 0.5)] * len(qm["sub_idxs"])
        d_gs = [8, 10] + [6] * len(qm["sub_idxs"])
        for mi in range(len(q_idxs)):
            for r, di in enumerate(top_i[mi]):
                di = int(di)
                add_rrf(di, r, d_ws[mi])
                if r < d_gs[mi]:
                    guaranteed.add(di)

        for (bi, bs_v), w, g, bd in [
            (bm25_search(bm25_mat, bm25_vocab, lem, qm["orig_q"], valid_mask, 50), 0.9, 5, bm25_o),
            (bm25_search(bm25_mat, bm25_vocab, lem, qm["decoded"], valid_mask, 50), 1.1, 6, bm25_d),
        ]:
            for r, (di, sc) in enumerate(zip(bi, bs_v)):
                di = int(di)
                add_rrf(di, r, w)
                bd[di] = float(sc)
                if r < g:
                    guaranteed.add(di)

        for sq in qm["sub_qs"]:
            bi, bs_v = bm25_search(bm25_mat, bm25_vocab, lem, sq, valid_mask, 40)
            for r, (di, sc) in enumerate(zip(bi, bs_v)):
                di = int(di)
                add_rrf(di, r, 1.0 / max(1.0, len(qm["sub_qs"]) ** 0.5))
                bm25_sm[di] = max(bm25_sm.get(di, 0.0), float(sc))
                if r < 4:
                    guaranteed.add(di)

        g_sorted = sorted(guaranteed, key=lambda d: -rrf[d])
        rest = sorted((d for d in rrf if d not in guaranteed), key=lambda d: -rrf[d])
        pool = (g_sorted + rest)[:60]

        pe = corpus_gpu[pool]
        with torch.inference_mode():
            p_sims = torch.matmul(qv, pe.T).float().cpu().numpy()
            dd = torch.matmul(pe, pe.T).float().cpu().numpy()

        cands = []
        for pi, di in enumerate(pool):
            sub_s = p_sims[2:, pi] if p_sims.shape[0] > 2 else np.array([p_sims[1, pi]])
            cands.append({
                "doc_idx": int(di), "post_id": int(post_ids[di]), "date": dates[di],
                "date_int": int(date_ints[di]), "channel": channels[di],
                "rrf": round(float(rrf[di]), 5),
                "dense_orig": round(float(p_sims[0, pi]), 5),
                "dense_dec": round(float(p_sims[1, pi]), 5),
                "dense_sub_max": round(float(sub_s.max()), 5),
                "dense_sub_k": int(sub_s.argmax()),
                "bm25_orig": round(float(bm25_o.get(di, 0.0)), 4),
                "bm25_dec": round(float(bm25_d.get(di, 0.0)), 4),
                "bm25_sub_max": round(float(bm25_sm.get(di, 0.0)), 4),
            })
        candidates_per_q.append((qm, cands, dd))
        if qm["split"] == "train":
            gold = gold_ev_map[qm["qid"]]
            if gold:
                hits = len(gold & {c["post_id"] for c in cands})
                tot1 += 1
                if hits >= 1: rec1 += 1
                if len(gold) >= 2:
                    tot2 += 1
                    if hits >= 2: rec2 += 1

    print(f"[Retrieve] Recall@60 >=1: {rec1}/{tot1} ({100*rec1/tot1:.2f}%) | >=2: {rec2}/{tot2} ({100*rec2/tot2:.2f}%)", flush=True)
    del corpus_gpu, corpus_embs
    torch.cuda.empty_cache()

    # 4. Cross-Encoder Reranking with BAAI/bge-reranker-v2-m3
    t_ce = time.time()
    ce_name = "BAAI/bge-reranker-v2-m3"
    print(f"[Rerank] Loading {ce_name}...", flush=True)
    ce_tok = AutoTokenizer.from_pretrained(ce_name)
    ce_mod = AutoModelForSequenceClassification.from_pretrained(ce_name, torch_dtype=torch.float16).to(device)
    ce_mod.eval()

    pair_q, pair_d, pair_map = [], [], []
    for qi, (qm, cands, _) in enumerate(candidates_per_q):
        q_str = qm["decoded"] if qm["decoded"] == qm["orig_q"] else f"{qm['decoded']} ({qm['orig_q']})"
        for ci, c in enumerate(cands):
            pair_q.append(q_str)
            pair_d.append(f"[{c['date']}] {texts[c['doc_idx']][:1100]}")
            pair_map.append((qi, ci))

    n_p = len(pair_q)
    order = np.argsort([len(pair_q[i]) + len(pair_d[i]) for i in range(n_p)])
    sc_out = np.zeros(n_p, dtype=np.float32)
    ce_bs = 64
    with torch.inference_mode():
        for s in range(0, n_p, ce_bs):
            idxs = order[s : s + ce_bs]
            enc = ce_tok([pair_q[i] for i in idxs], [pair_d[i] for i in idxs], padding=True, truncation=True, max_length=384, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sc_out[idxs] = ce_mod(**enc).logits.squeeze(-1).float().cpu().numpy()
            if (s // ce_bs) % 150 == 0 or s + ce_bs >= n_p:
                done = min(s + ce_bs, n_p)
                el = time.time() - t_ce
                print(f"  CE reranked {done}/{n_p} ({done/max(el,1e-3):.0f} pairs/s, {el:.1f}s)", flush=True)

    for (qi, ci), sc in zip(pair_map, sc_out):
        candidates_per_q[qi][1][ci]["ce_score"] = round(float(sc), 5)

    # Sub-query CE on top 22 candidates when len(sub_qs) >= 2
    sq_q, sq_d, sq_map = [], [], []
    for qi, (qm, cands, _) in enumerate(candidates_per_q):
        if len(qm["sub_qs"]) >= 2:
            top_ci = np.argsort([-c["ce_score"] for c in cands])[:22]
            for ci in top_ci:
                c = cands[int(ci)]
                dt = f"[{c['date']}] {texts[c['doc_idx']][:1100]}"
                for sk, sq in enumerate(qm["sub_qs"]):
                    sq_q.append(sq); sq_d.append(dt); sq_map.append((qi, int(ci), sk))

    if sq_q:
        print(f"[Rerank] Scoring {len(sq_q)} sub-query pairs...", flush=True)
        n_sq = len(sq_q)
        so = np.argsort([len(sq_q[i]) + len(sq_d[i]) for i in range(n_sq)])
        ss = np.zeros(n_sq, dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, n_sq, ce_bs):
                idxs = so[s : s + ce_bs]
                enc = ce_tok([sq_q[i] for i in idxs], [sq_d[i] for i in idxs], padding=True, truncation=True, max_length=384, return_tensors="pt")
                enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    ss[idxs] = ce_mod(**enc).logits.squeeze(-1).float().cpu().numpy()
        for (qi, ci, sk), sc in zip(sq_map, ss):
            c = candidates_per_q[qi][1][ci]
            c.setdefault("ce_subs", {})[str(sk)] = round(float(sc), 5)

    ap5_vals, r1, r5, r20 = [], 0, 0, 0
    out_recs = []
    for qi, (qm, cands, dd) in enumerate(candidates_per_q):
        for ci, c in enumerate(cands):
            c["_ci"] = ci
            subs = c.get("ce_subs", {})
            c["ce_sub_max"] = max(subs.values()) if subs else c["ce_score"]
            c["rank_score"] = 0.75 * c["ce_score"] + 0.25 * c["ce_sub_max"]
        cands.sort(key=lambda c: -c["rank_score"])
        t1 = cands[0]["_ci"]
        t3 = [c["_ci"] for c in cands[:3]]
        for c in cands:
            oi = c["_ci"]
            c["cos_top1"] = round(float(dd[oi, t1]), 4)
            c["cos_top3_max"] = round(float(max(dd[oi, k] for k in t3)), 4)
            del c["_ci"]
        top30 = cands[:30]
        if qm["split"] == "train":
            gold = gold_ev_map[qm["qid"]]
            if gold:
                pids = [c["post_id"] for c in top30]
                ap5_vals.append(ap5(pids[:5], gold))
                if pids[0] in gold: r1 += 1
                if set(pids[:5]) & gold: r5 += 1
                if set(pids[:20]) & gold: r20 += 1
        out_recs.append({
            "qid": qm["qid"], "split": qm["split"], "asked_at": qm["asked_at"],
            "answer_format": qm["answer_format"], "orig_q": qm["orig_q"],
            "decoded": qm["decoded"], "sub_qs": qm["sub_qs"], "candidates": top30,
        })

    print(f"[Rerank] Train R@1={100*r1/tot1:.2f}% R@5={100*r5/tot1:.2f}% R@20={100*r20/tot1:.2f}% | Mean AP@5={100*np.mean(ap5_vals):.2f}%", flush=True)
    out_p = WORK_DIR / "candidates_reranked.jsonl.gz"
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        for r in out_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Stage2] Done in {time.time() - t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
