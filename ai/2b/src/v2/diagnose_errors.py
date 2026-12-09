"""Detailed error diagnostics for Task 2B OOF predictions: separates retrieval misses, answer errors, and AP@5 losses."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import DATA_DIR, evaluate_predictions, load_corpus, load_train
import sys

sys.path.insert(0, str(DATA_DIR))
import score as official_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--cands", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    train_df = load_train()
    corpus = load_corpus()
    pdate = dict(zip(corpus["post_id"].values.astype(int), corpus["date_str"].tolist()))

    cands_map = {}
    with gzip.open(args.cands, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cands_map[rec["qid"]] = {c["post_id"] for c in rec["candidates"]}

    preds = {}
    with open(args.preds, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                preds[d["qid"]] = d

    items = official_score.load_gold([str(DATA_DIR / "train.csv")])
    items = [it for it in items if it["id"] in preds]
    rows = [official_score.score_item(it, preds[it["id"]]) for it in items]
    evaluate_predictions({q: preds[q] for q in preds if q in {it["id"] for it in items}}, subset=(len(items) < 800))

    q_meta = {r["qid"]: dict(r) for _, r in train_df.iterrows()}
    total_w = sum(r["w"] for r in rows)

    wrong_with_gold_in_pool = 0
    wrong_no_gold_in_pool = 0
    conf_buckets = defaultdict(list)

    losses = []
    for r in rows:
        qid = r["qid"]
        m = q_meta[qid]
        p = preds[qid]
        gold_ev = set(m["gold_evidence"])
        pool = cands_map.get(qid, set())
        has_ev_in_pool = (not gold_ev) or bool(gold_ev & pool)
        if r["a"] < 0:
            if has_ev_in_pool:
                wrong_with_gold_in_pool += 1
            else:
                wrong_no_gold_in_pool += 1
        conf = float(p.get("confidence", 0.5) or 0.5)
        b = int(min(conf * 5, 4))
        conf_buckets[b].append(r["a"] > 0)
        loss_pts = 100.0 * r["w"] * (1.0 - r["s"]) / total_w
        losses.append((loss_pts, r, m, p, has_ev_in_pool))

    print(f"\nWrong answers: {wrong_with_gold_in_pool} with gold in pool, {wrong_no_gold_in_pool} retrieval misses.")
    print("Accuracy by confidence bucket:")
    for b in sorted(conf_buckets):
        xs = conf_buckets[b]
        print(f"  conf [{b*0.2:.1f}-{(b+1)*0.2:.1f}]: n={len(xs):3d}, acc={100*sum(xs)/len(xs):.1f}%")

    losses.sort(key=lambda x: -x[0])
    print(f"\nTop {args.top_n} highest-loss errors:")
    for loss_pts, r, m, p, has_pool in losses[: args.top_n]:
        g_dates = sorted({pdate.get(e, "?") for e in m["gold_evidence"]})
        print(
            f"  [-{loss_pts:.2f} pts] [{m['level']}/{m['answer_format']}] {r['qid']} "
            f"gold={m['answer']!r} pred={p['answer']!r} (a={r['a']}, e={r['e']:.2f}, pool={has_pool}, conf={p.get('confidence')})"
        )
        print(f"    Q ({m['asked_at']}): {m['question'][:140]}")
        print(f"    gold_dates={g_dates[:4]} | calc={p.get('calc_type')} ({p.get('date_start')}..{p.get('date_end')}, expr={p.get('python_expr')})")
        print(f"    reason: {str(p.get('reasoning',''))[:180]}")


if __name__ == "__main__":
    main()
