import os
"""Colab Stage 3 (Fast vLLM): 14B AWQ LLM Reader with Python date/math verification (10x faster than HF bnb on T4)."""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import pandas as pd

import subprocess
from stage3_reader import (
    DATA_DIR,
    SYSTEM_PROMPT,
    WORK_DIR,
    build_prompt,
    compute_verified_answer,
    open_candidates,
    parse_llm_json,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    ap.add_argument("--tag", default="qwen25_14b_awq")
    ap.add_argument("--max-posts", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=800)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--max-tokens", type=int, default=480)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--quantization", default="awq")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--backup-cmd", default="")
    ap.add_argument("--backup-every", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    corpus = pd.read_parquet(DATA_DIR / "corpus.parquet", columns=["post_id", "text"])
    text_map = dict(zip(corpus["post_id"].values.astype(int), corpus["text"].fillna("").tolist()))
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    row_map = {r["qid"]: dict(r) for _, r in train_df.iterrows()}
    row_map.update({r["qid"]: dict(r) for _, r in test_df.iterrows()})

    items = []
    with open_candidates() as f:
        for line in f:
            rec = json.loads(line)
            qid = rec["qid"]
            row = row_map[qid]
            unit = "" if pd.isna(row.get("unit")) else str(row["unit"])
            options_str = "" if pd.isna(row.get("options")) else str(row["options"])
            items.append({
                "qid": qid, "split": rec["split"], "answer_format": rec["answer_format"], "unit": unit,
                "options": options_str,
                "cand_pids": [c["post_id"] for c in rec["candidates"]],
                "user_prompt": build_prompt(rec, row, text_map, max_posts=args.max_posts, max_chars=args.max_chars),
            })

    out_jsonl = WORK_DIR / f"preds_{args.tag}.jsonl"
    preds = {}
    if out_jsonl.exists():
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    # Retry previously truncated skips automatically!
                    if d.get("answer") == "skip" and not str(d.get("reasoning", "")).strip():
                        continue
                    preds[d["qid"]] = d
    todo = [it for it in items if it["qid"] not in preds]
    print(f"[vLLM:{args.tag}] Done={len(preds)}/{len(items)}, remaining={len(todo)}", flush=True)

    if todo:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        max_tok = 900 if args.enable_thinking else args.max_tokens
        max_in_tok = args.max_model_len - max_tok - 64
        prompts = []
        for it in todo:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["user_prompt"]}]
            try:
                ps = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
                )
            except TypeError:
                ps = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(ps, add_special_tokens=False)
            if len(ids) > max_in_tok:
                # Truncate middle of user prompt safely while keeping assistant generation suffix
                ps = tokenizer.decode(ids[:max_in_tok - 20] + ids[-20:], skip_special_tokens=False)
            prompts.append(ps)

        llm_kwargs = dict(
            model=args.model,
            dtype="half",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            trust_remote_code=True,
        )
        if args.quantization and args.quantization != "none":
            llm_kwargs["quantization"] = args.quantization

        print(f"[vLLM:{args.tag}] Loading {args.model}...", flush=True)
        llm = LLM(**llm_kwargs)
        sp = SamplingParams(temperature=0.0, max_tokens=max_tok)

        chunk = args.chunk
        t_gen = time.time()
        with open(out_jsonl, "a", encoding="utf-8") as fout:
            for ci, s in enumerate(range(0, len(todo), chunk)):
                b_items = todo[s : s + chunk]
                b_prompts = prompts[s : s + chunk]
                outputs = llm.generate(b_prompts, sp)
                for it, out_obj in zip(b_items, outputs):
                    raw_txt = out_obj.outputs[0].text
                    obj = parse_llm_json(raw_txt)
                    ans = compute_verified_answer(obj, it["answer_format"], it["unit"], it["options"])
                    valid_pids = set(it["cand_pids"])
                    ev_raw = obj.get("evidence") or []
                    ev_clean = []
                    for x in ev_raw:
                        try:
                            xi = int(x)
                            if xi in valid_pids and xi not in ev_clean:
                                ev_clean.append(xi)
                        except Exception:
                            pass
                    if ans != "no_info":
                        for pid in it["cand_pids"]:
                            if len(ev_clean) >= 5: break
                            if pid not in ev_clean: ev_clean.append(pid)
                    else:
                        ev_clean = []
                    res = {
                        "qid": it["qid"], "split": it["split"], "answer": ans,
                        "raw_answer": str(obj.get("answer", "")), "evidence": ev_clean[:5],
                        "llm_evidence": [int(x) for x in ev_raw if str(x).isdigit()],
                        "confidence": float(obj.get("confidence", 0.5) or 0.5),
                        "calc_type": obj.get("calc_type"), "date_start": obj.get("date_start"),
                        "date_end": obj.get("date_end"), "python_expr": obj.get("python_expr"),
                        "reasoning": obj.get("reasoning", ""),
                    }
                    preds[it["qid"]] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
                done = min(s + chunk, len(todo))
                el = time.time() - t_gen
                print(f"  [vLLM:{args.tag}] {done}/{len(todo)} ({done/max(el,1e-3):.2f} q/s, {el:.1f}s)", flush=True)
                if args.backup_cmd and ((ci + 1) % args.backup_every == 0 or done == len(todo)):
                    print(f"  [vLLM:{args.tag}] Running checkpoint backup...", flush=True)
                    subprocess.run(args.backup_cmd, shell=True, check=False)

    sys.path.insert(0, str(DATA_DIR))
    import score as official_score
    import submission as official_submission

    oof_csv = WORK_DIR / f"oof_{args.tag}.csv"
    sub_csv = WORK_DIR / f"sub_{args.tag}.csv"
    for df, path in [(train_df, oof_csv), (test_df, sub_csv)]:
        pd.DataFrame([
            {"qid": qid, "answer": preds[qid]["answer"], "evidence": " ".join(str(x) for x in preds[qid]["evidence"][:5])}
            for qid in df["qid"].tolist()
        ]).to_csv(path, index=False)

    print(f"\n=== OFFICIAL TRAIN SCORE ({args.tag}) ===", flush=True)
    rows, sm = official_score.run(str(oof_csv), gold=[str(DATA_DIR / "train.csv")])
    official_score.show(sm)
    rc = official_submission.main([str(sub_csv), "--questions", str(DATA_DIR / "test.csv"), "--corpus", str(DATA_DIR / "corpus.parquet")])
    print(f"Test validation rc={rc}, total elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
