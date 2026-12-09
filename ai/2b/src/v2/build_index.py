"""Build fast sparse BM25 (scipy CSR) and dense (BGE-M3 / E5) indexes over corpus.parquet."""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from common import FastLemmatizer, RUNS_DIR, load_corpus

MONTH_NAMES_RU = {
    1: "январь", 2: "февраль", 3: "март", 4: "апрель",
    5: "май", 6: "июнь", 7: "июль", 8: "август",
    9: "сентябрь", 10: "октябрь", 11: "ноябрь", 12: "декабрь",
}


def build_bm25_index(corpus_df, out_dir: Path, k1: float = 1.5, b: float = 0.75) -> None:
    t0 = time.time()
    out_path = out_dir / "bm25_csr.npz"
    meta_path = out_dir / "bm25_vocab.pkl"
    if out_path.exists() and meta_path.exists():
        print(f"[BM25] Already exists at {out_path}, skipping.")
        return

    lem = FastLemmatizer()
    n_docs = len(corpus_df)
    texts = corpus_df["text"].fillna("").tolist()
    dates = corpus_df["date_str"].tolist()

    print(f"[BM25] Tokenizing & lemmatizing {n_docs} posts...")
    doc_tfs: list[Counter[str]] = []
    df_counts: Counter[str] = Counter()
    doc_lens = np.zeros(n_docs, dtype=np.float32)

    for i, (txt, dstr) in enumerate(tqdm(zip(texts, dates), total=n_docs, desc="BM25 lemmatize")):
        toks = lem.tokenize(txt, drop_stop=True)
        # Add year and month name tokens from publication date
        yr = dstr[:4]
        mo = int(dstr[5:7])
        toks.append(yr)
        toks.append(MONTH_NAMES_RU[mo])
        c = Counter(toks)
        doc_tfs.append(c)
        doc_lens[i] = len(toks)
        for term in c:
            df_counts[term] += 1

    # Keep terms with df >= 2 (removes single-typo noise, shrinks vocab drastically)
    vocab = {term: idx for idx, term in enumerate(t for t, df in df_counts.items() if df >= 2)}
    n_vocab = len(vocab)
    avgdl = float(doc_lens.mean())
    print(f"[BM25] Vocab size (df>=2): {n_vocab}, avgdl={avgdl:.1f}")

    # Compute IDF
    idf = np.zeros(n_vocab, dtype=np.float32)
    for term, idx in vocab.items():
        df = df_counts[term]
        idf[idx] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    # Build CSR matrix with precomputed BM25 TF-norm * IDF weights
    # So score(q, d) = sum_{t in q} q_tf * matrix[d, t]
    rows = []
    cols = []
    vals = []
    for i, c in enumerate(doc_tfs):
        dl = doc_lens[i]
        denom_base = k1 * (1.0 - b + b * dl / avgdl)
        for term, tf in c.items():
            idx = vocab.get(term)
            if idx is not None:
                w = idf[idx] * (tf * (k1 + 1.0)) / (tf + denom_base)
                rows.append(i)
                cols.append(idx)
                vals.append(w)

    mat = sp.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_docs, n_vocab),
        dtype=np.float32,
    )
    sp.save_npz(out_path, mat)
    with open(meta_path, "wb") as f:
        pickle.dump({"vocab": vocab, "idf": idf, "lemma_cache": lem._cache}, f)
    print(f"[BM25] Saved CSR ({mat.shape}, nnz={mat.nnz}) in {time.time() - t0:.1f}s")


def build_dense_index(
    corpus_df,
    out_dir: Path,
    model_name: str = "BAAI/bge-m3",
    tag: str = "bge_m3",
    max_length: int = 384,
    batch_size: int = 64,
    prefix: str = "",
) -> None:
    t0 = time.time()
    emb_path = out_dir / f"dense_{tag}.npy"
    info_path = out_dir / f"dense_{tag}_info.json"
    if emb_path.exists() and info_path.exists():
        print(f"[Dense:{tag}] Already exists at {emb_path}, skipping.")
        return

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Dense:{tag}] Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    model.to(device)
    model.eval()

    texts = corpus_df["text"].fillna("").tolist()
    dates = corpus_df["date_str"].tolist()
    n_docs = len(texts)

    # Prepend publication date for temporal grounding
    inputs_text = [f"{prefix}[{d}] {t}" for d, t in zip(dates, texts)]

    # Sort by character length for minimal padding (2-3x speedup)
    order = np.argsort([len(s) for s in inputs_text])
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_docs)
    sorted_texts = [inputs_text[i] for i in order]

    is_bge_m3 = "bge-m3" in model_name.lower()
    all_embs = None

    with torch.inference_mode():
        for start in tqdm(range(0, n_docs, batch_size), desc=f"Encode {tag}"):
            batch = sorted_texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            if is_bge_m3:
                emb = out.last_hidden_state[:, 0]  # CLS pooling for BGE-M3
            else:
                # Mean pooling for E5 / generic
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1).half().cpu().numpy()
            if all_embs is None:
                all_embs = np.empty((n_docs, emb.shape[1]), dtype=np.float16)
            all_embs[start : start + len(batch)] = emb

    # Restore original corpus order
    all_embs = all_embs[inv_order]
    np.save(emb_path, all_embs)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model_name": model_name, "tag": tag, "max_length": max_length, "prefix": prefix, "shape": list(all_embs.shape)},
            f,
            indent=2,
        )
    print(f"[Dense:{tag}] Saved {all_embs.shape} float16 embeddings in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "index")
    parser.add_argument("--skip-bm25", action="store_true")
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--tag", type=str, default="bge_m3")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--prefix", type=str, default="")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_df = load_corpus()

    # Save lightweight aligned arrays for fast retrieval
    np.save(args.out_dir / "post_ids.npy", corpus_df["post_id"].values.astype(np.int64))
    np.save(args.out_dir / "date_ints.npy", corpus_df["date_int"].values.astype(np.int32))

    if not args.skip_bm25:
        build_bm25_index(corpus_df, args.out_dir)
    if not args.skip_dense:
        build_dense_index(
            corpus_df,
            args.out_dir,
            model_name=args.model,
            tag=args.tag,
            max_length=args.max_length,
            batch_size=args.batch_size,
            prefix=args.prefix,
        )


if __name__ == "__main__":
    main()
