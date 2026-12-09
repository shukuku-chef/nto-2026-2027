"""Fast local LLM Query Expansion & Decomposition via Ollama /api/chat with native JSON mode."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import RUNS_DIR, load_test, load_train

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = """Ты — эксперт по поиску новостей в городских пабликах Нижнего Новгорода и Нижегородской области (2024–2026 гг.).
Вопросы жителей часто используют иносказания и эвфемизмы вместо прямых названий:
- «парк с названием альпийской страны» -> парк «Швейцария»
- «парк имени весеннего праздника» -> парк имени 1 Мая
- «главный насос организма» -> сердце
- «подъём по рельсам к крепостной стене / вагончик по склону кремля» -> фуникулёр в Нижегородском кремле
- «перелёт в кабинках через Волгу на Бор» -> канатная дорога Нижний Новгород – Бор
- «крылатое / скоростное судно» -> Валдай / Метеор
- «нижегородские хоккеисты» -> ХК «Торпедо»
- «нижегородские футболисты» -> ФК «Пари НН»
- «соседний округ нефтепереработчиков» -> Кстово / Кстовский округ
- «городок ножовщиков под Павловом» -> Ворсма
- «шведский мебельный гипермаркет в Меге у Федяково» -> ИКЕА / IKEA Мега Федяково
- «зелёный зубастый / зелёный хищник под мостом к ярмарке» -> граффити крокодила у Канавинского моста
- «американский производитель процессоров» -> Intel
- «бесплатная айти-школа банка» -> «Школа 21» Сбера

Верни СТРОГО JSON с двумя полями:
- "decoded": переформулированный вопрос с раскрытыми реальными названиями объектов и мест.
- "queries": список из 2–4 коротких поисковых запросов (4–12 слов). Если вопрос про интервал МЕЖДУ двумя событиями или СРАВНЕНИЕ двух объектов, ОБЯЗАТЕЛЬНО сделай отдельный запрос для события/объекта 1 и отдельный запрос для события/объекта 2!"""


def build_user_msg(row) -> str:
    parts = [f"Дата вопроса: {row['asked_at']}", f"Формат: {row['answer_format']}"]
    if pd.notna(row.get("unit")) and str(row["unit"]).strip():
        parts.append(f"Единица: {row['unit']}")
    parts.append(f"Вопрос: {row['question']}")
    if pd.notna(row.get("options")) and str(row["options"]).strip():
        parts.append(f"Варианты: {row['options']}")
    return "\n".join(parts)


def call_ollama(user_msg: str, model: str) -> dict:
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 160, "num_ctx": 1024},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if "qwen3" in model.lower():
        body["think"] = False
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(OLLAMA_CHAT_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["message"]["content"]
    return json.loads(txt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "expanded_queries.jsonl")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    train_df = load_train()
    test_df = load_test()
    all_df = pd.concat([
        train_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="train"),
        test_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="test"),
    ], ignore_index=True)

    done_qids = set()
    if args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_qids.add(json.loads(line)["qid"])
        print(f"[OllamaExpand] Resuming: {len(done_qids)}/{len(all_df)} already done.")

    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as fout:
        for _, row in tqdm(all_df.iterrows(), total=len(all_df), desc=f"Expand ({args.model})"):
            qid = row["qid"]
            if qid in done_qids:
                continue
            orig_q = str(row["question"])
            try:
                obj = call_ollama(build_user_msg(row), args.model)
                decoded = str(obj.get("decoded") or orig_q).strip()
                queries = [str(q).strip() for q in (obj.get("queries") or []) if str(q).strip()][:4]
                if not queries:
                    queries = [decoded]
            except Exception as e:
                decoded = orig_q
                queries = [orig_q]
            rec = {
                "qid": qid,
                "split": row["split"],
                "question": orig_q,
                "decoded": decoded,
                "queries": queries,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
    print(f"[OllamaExpand] Done in {time.time() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
