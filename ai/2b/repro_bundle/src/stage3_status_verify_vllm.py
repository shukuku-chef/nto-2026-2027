"""Stage 3B (vLLM): Targeted Status 'done' vs 'promised'/'postponed' Verifier (Qwen/Qwen3-8B-AWQ)."""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from stage3_reader import (
    DATA_DIR,
    WORK_DIR,
    build_prompt,
    compute_verified_answer,
    open_candidates,
    parse_llm_json,
)

STATUS_VERIFY_SYSTEM = """Ты — строгий аудитор статусов по архиву новостей Нижегородской области (2024–2026).
Тебе дан вопрос формата status, дата вопроса (asked_at) и посты строго не позже asked_at.
Ранее аналитик ответил "done", но аналитики часто ОШИБОЧНО ставят "done", когда событие на самом деле только обещано/запланировано!

ТВОЯ ЗАДАЧА — ЖЁСТКО ПРОВЕРИТЬ:
- Ставь "done" ТОЛЬКО если в одном из постов с датой <= asked_at ПРЯМО в прошедшем времени подтверждается, что итоговое действие из вопроса УЖЕ ЗАВЕРШЕНО / ОТКРЫТО / ЗАПУЩЕНО / ВСТУПИЛО В СИЛУ до asked_at.
- Ставь "promised" если:
  * в постах до asked_at событие только планируется, обещано, строится, ремонтируется, или указана будущая дата открытия/вступления в силу (> asked_at),
  * ИЛИ плановый срок уже прошёл, но нет поста, прямо подтверждающего завершение!
- Ставь "postponed" если в постах до asked_at прямо сообщается о переносе сроков на более позднюю дату.
- Ставь "cancelled" если прямо сообщается об отмене/отказе.

Верни СТРОГО JSON:
{"answer": "done|promised|postponed|cancelled", "evidence": [12345], "confidence": 0.9, "reasoning": "1 предложение на русском"}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-preds", type=Path, required=True)
    ap.add_argument("--out-preds", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
    ap.add_argument("--quantization", default="awq")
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

    cands_map = {}
    with open_candidates() as f:
        for line in f:
            rec = json.loads(line)
            cands_map[rec["qid"]] = rec

    base_preds = {}
    with open(args.in_preds, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                base_preds[d["qid"]] = d

    target_qids = [
        qid for qid, p in base_preds.items()
        if qid in cands_map and cands_map[qid]["answer_format"] == "status" and p["answer"] == "done"
    ]
    print(f"[StatusVerify-vLLM] Checking {len(target_qids)} status=='done' predictions...", flush=True)

    updated = dict(base_preds)
    flipped = 0
    if target_qids:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        prompts = []
        for qid in target_qids:
            p_txt = build_prompt(cands_map[qid], row_map[qid], text_map, max_posts=8, max_chars=800)
            msgs = [{"role": "system", "content": STATUS_VERIFY_SYSTEM}, {"role": "user", "content": p_txt}]
            try:
                ps = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                ps = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(ps)

        llm_kwargs = dict(
            model=args.model, dtype="half", max_model_len=6144,
            gpu_memory_utilization=0.90, enforce_eager=True, trust_remote_code=True,
        )
        if args.quantization and args.quantization != "none":
            llm_kwargs["quantization"] = args.quantization
        llm = LLM(**llm_kwargs)
        outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=220))
        for qid, out_obj in zip(target_qids, outputs):
            obj = parse_llm_json(out_obj.outputs[0].text)
            ans = compute_verified_answer(obj, "status", "")
            if ans in ("done", "promised", "postponed", "cancelled") and ans != "done":
                flipped += 1
                new_p = dict(base_preds[qid])
                new_p["answer"] = ans
                new_p["status_verified"] = True
                new_p["reasoning"] = str(obj.get("reasoning", "")) or new_p.get("reasoning", "")
                updated[qid] = new_p

    with open(args.out_preds, "w", encoding="utf-8") as f:
        for p in updated.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[StatusVerify-vLLM] Flipped {flipped}/{len(target_qids)} in {time.time() - t0:.1f}s -> {args.out_preds}", flush=True)


if __name__ == "__main__":
    main()
