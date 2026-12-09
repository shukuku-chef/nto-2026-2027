"""Fast local BGE-M3 dense indexing over all 142,226 corpus posts via Ollama /api/embed."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import RUNS_DIR, load_corpus, load_test, load_train

OLLAMA_URL = "http://127.0.0.1:11434/api/embed"


def ollama_embed_batch(texts: list[str], model: str = "bge-m3") -> np.ndarray:
    payload = json.dumps({"model": model, "input": texts, "truncate": True}).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    arr = np.asarray(data["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.clip(norms, 1e-9, None)
    return arr.astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "index")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus()
    n_docs = len(corpus)
    texts = [
        f"[{d}] {t[:args.max_chars]}"
        for d, t in zip(corpus["date_str"].tolist(), corpus["text"].fillna("").tolist())
    ]

    emb_path = args.out_dir / "dense_bge_m3.npy"
    ckpt_path = args.out_dir / "dense_bge_m3_ckpt.json"

    # Sort by length for optimal batching
    order = np.argsort([len(s) for s in texts])
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_docs)
    sorted_texts = [texts[i] for i in order]

    # Probe dim
    probe = ollama_embed_batch(sorted_texts[:2], model=args.model)
    dim = probe.shape[1]
    print(f"[OllamaIndex] model={args.model}, n_docs={n_docs}, dim={dim}")

    tmp_path = args.out_dir / "dense_bge_m3_sorted.dat"
    start_idx = 0
    if ckpt_path.exists() and tmp_path.exists():
        start_idx = json.loads(ckpt_path.read_text()).get("done", 0)
        print(f"[OllamaIndex] Resuming from {start_idx}/{n_docs}")
        mm = np.memmap(tmp_path, dtype=np.float16, mode="r+", shape=(n_docs, dim))
    else:
        mm = np.memmap(tmp_path, dtype=np.float16, mode="w+", shape=(n_docs, dim))

    t0 = time.time()
    bs = args.batch_size
    pbar = tqdm(total=n_docs, initial=start_idx, desc="BGE-M3 Ollama")
    for s in range(start_idx, n_docs, bs):
        batch = sorted_texts[s : s + bs]
        try:
            embs = ollama_embed_batch(batch, model=args.model)
        except Exception as e:
            print(f"\n[Warn] Batch {s} failed ({e}), retrying item-by-item...")
            embs = np.vstack([ollama_embed_batch([x[:600]], model=args.model) for x in batch])
        mm[s : s + len(batch)] = embs
        pbar.update(len(batch))
        if (s // bs) % 100 == 0:
            mm.flush()
            ckpt_path.write_text(json.dumps({"done": s + len(batch)}))
    pbar.close()
    mm.flush()

    # Reorder back to corpus order and save .npy
    final_embs = np.empty((n_docs, dim), dtype=np.float16)
    final_embs[:] = mm[inv_order]
    np.save(emb_path, final_embs)
    del mm
    if tmp_path.exists():
        tmp_path.unlink()
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[OllamaIndex] Saved {emb_path} {final_embs.shape} in {time.time() - t0:.1f}s")

    # Also encode original questions
    train_df = load_train()
    test_df = load_test()
    q_ids = train_df["qid"].tolist() + test_df["qid"].tolist()
    q_texts = train_df["question"].fillna("").tolist() + test_df["question"].fillna("").tolist()
    q_embs = np.vstack([
        ollama_embed_batch(q_texts[i : i + bs], model=args.model)
        for i in range(0, len(q_texts), bs)
    ])
    np.save(args.out_dir / "orig_q_bge_m3.npy", q_embs)
    (args.out_dir / "orig_q_ids.json").write_text(json.dumps(q_ids), encoding="utf-8")
    print(f"[OllamaIndex] Encoded {len(q_ids)} original questions.")


if __name__ == "__main__":
    main()
