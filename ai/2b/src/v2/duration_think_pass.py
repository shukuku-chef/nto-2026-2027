"""Targeted Thinking-Mode (qwen3:8b think=True) pass on calendar duration questions (unit: дней/суток/месяцев)."""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import RUNS_DIR, load_corpus, load_test, load_train
from ollama_reader import OLLAMA_CHAT_URL, build_user_prompt, compute_verified_answer

DURATION_SYSTEM = """Ты — эксперт по точным календарным расчётам по архиву новостей Нижнего Новгорода (2024–2026).
Твоя задача — найти ТОЧНЫЕ две даты (date_start и date_end в формате YYYY-MM-DD) по приведённым постам (строго <= asked_at).

КРИТИЧЕСКИЕ ПРАВИЛА ДЛЯ ДАТ:
1. «от/до новости / известия / сообщения о X» -> ВСЕГДА бери ДАТУ ПУБЛИКАЦИИ (date=...) САМОГО РАННЕГО поста об X, а НЕ дату будущего события внутри текста!
2. «от/до события / дня / запуска / открытия / объявленной даты X» -> бери точную дату самого события из текста поста (если в посте написано «вчера» -> date - 1 день; «завтра» -> date + 1 день; если дата события не названа -> date поста).
3. Если в вопросе «сколько полных месяцев» -> calc_type="date_diff_full_months". Если «дней» / «суток» -> calc_type="date_diff_days". Python сам вычислит разность точно по date_start и date_end!
4. Верни СТРОГО валидный JSON (reasoning кратко, 1 предложение на русском):
{"calc_type": "date_diff_days|date_diff_full_months", "date_start": "YYYY-MM-DD", "date_end": "YYYY-MM-DD", "answer": "0", "evidence": [12345], "confidence": 0.9, "reasoning": "кратко"}"""


def call_think(user_msg: str, model: str = "qwen3:8b") -> dict:
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "think": True,
        "options": {"temperature": 0.0, "num_predict": 650, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": DURATION_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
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

    # Select all duration questions (test first, then train)
    dur_qids = []
    for df in (te, tr):
        u = df["unit"].fillna("").astype(str).str.lower()
        for q in df.loc[u.str.contains("дней|суток|месяц"), "qid"].tolist():
            dur_qids.append(q)

    out_path = RUNS_DIR / "stage3" / "preds_qwen3_8b_dur_think.jsonl"
    done = {}
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                done[d["qid"]] = d

    print(f"[DurThink] Total duration qids={len(dur_qids)}, already done={len(done)}", flush=True)
    with open(out_path, "a", encoding="utf-8") as fout:
        for qid in tqdm(dur_qids, desc="DurThink"):
            if qid in done:
                continue
            row = row_map[qid]
            rec = cands_map[qid]
            unit = str(row.get("unit") or "")
            cand_pids = [c["post_id"] for c in rec["candidates"]]
            valid_pids = set(cand_pids)
            prompt = build_user_prompt(rec, row, text_map, max_posts=8, max_chars=850)
            try:
                obj = call_think(prompt)
                ans = compute_verified_answer(obj, rec["answer_format"], unit)
                if ans == "skip":
                    raise ValueError("skip fallback")
                ev_raw = obj.get("evidence") or []
                ev_clean = list(dict.fromkeys(int(x) for x in ev_raw if str(x).isdigit() and int(x) in valid_pids))
                for pid in cand_pids:
                    if len(ev_clean) >= 5:
                        break
                    if pid not in ev_clean:
                        ev_clean.append(pid)
                res = {
                    "qid": qid, "split": rec["split"], "answer": ans,
                    "raw_answer": str(obj.get("answer", "")), "evidence": ev_clean[:5],
                    "llm_evidence": [int(x) for x in ev_raw if str(x).isdigit()],
                    "confidence": float(obj.get("confidence", 0.7) or 0.7),
                    "calc_type": obj.get("calc_type"), "date_start": obj.get("date_start"),
                    "date_end": obj.get("date_end"), "python_expr": obj.get("python_expr"),
                    "reasoning": obj.get("reasoning", ""), "dur_think": True,
                }
            except Exception as e:
                res = dict(base_preds[qid])
                res["dur_think_err"] = str(e)
            done[qid] = res
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            fout.flush()

    # Merge into full 1200 predictions file
    merged_path = RUNS_DIR / "stage3" / "preds_qwen3_8b_with_dur_think.jsonl"
    with open(merged_path, "w", encoding="utf-8") as f:
        for qid, p in base_preds.items():
            f.write(json.dumps(done.get(qid, p), ensure_ascii=False) + "\n")
    print(f"[DurThink] Done in {time.time() - t0:.1f}s -> {merged_path}", flush=True)


if __name__ == "__main__":
    main()
