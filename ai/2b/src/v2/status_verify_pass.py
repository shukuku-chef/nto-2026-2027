"""Fast targeted verifier for status=='done' predictions (catches false 'done' that are actually 'promised'/'postponed')."""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import RUNS_DIR, load_corpus, load_test, load_train
from ollama_reader import OLLAMA_CHAT_URL, build_user_prompt, compute_verified_answer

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


def call_verify(user_msg: str, model: str = "qwen3:8b") -> dict:
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 220, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": STATUS_VERIFY_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return json.loads(data["message"]["content"])


def main():
    t0 = time.time()
    corpus = load_corpus()
    text_map = dict(zip(corpus["post_id"].values.astype(int), corpus["text"].fillna("").tolist()))
    tr = load_train()
    te = load_test()
    row_map = {r["qid"]: dict(r) for _, r in tr.iterrows()}
    row_map.update({r["qid"]: dict(r) for _, r in te.iterrows()})

    cands_map = {
        json.loads(l)["qid"]: json.loads(l)
        for l in open(RUNS_DIR / "from_colab" / "candidates_reranked.jsonl", encoding="utf-8")
        if l.strip()
    }
    base_preds = {
        json.loads(l)["qid"]: json.loads(l)
        for l in open(RUNS_DIR / "stage3" / "preds_qwen3_8b_clean.jsonl", encoding="utf-8")
        if l.strip()
    }

    target_qids = [
        qid for qid, p in base_preds.items()
        if cands_map[qid]["answer_format"] == "status" and p["answer"] == "done"
    ]
    print(f"[StatusVerify] Checking {len(target_qids)} status=='done' predictions...", flush=True)

    flipped = 0
    updated = dict(base_preds)
    for qid in tqdm(target_qids, desc="StatusVerify"):
        row = row_map[qid]
        rec = cands_map[qid]
        prompt = build_user_prompt(rec, row, text_map, max_posts=8, max_chars=800)
        try:
            obj = call_verify(prompt)
            ans = compute_verified_answer(obj, "status", "")
            if ans in ("done", "promised", "postponed", "cancelled") and ans != "done":
                flipped += 1
                new_p = dict(base_preds[qid])
                new_p["answer"] = ans
                new_p["status_verified"] = True
                new_p["reasoning"] = str(obj.get("reasoning", "")) or new_p.get("reasoning", "")
                updated[qid] = new_p
        except Exception as e:
            print(f"  [warn] {qid}: {e}", flush=True)

    out_path = RUNS_DIR / "stage3" / "preds_qwen3_8b_verified.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for p in updated.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[StatusVerify] Flipped {flipped}/{len(target_qids)} false 'done' in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
