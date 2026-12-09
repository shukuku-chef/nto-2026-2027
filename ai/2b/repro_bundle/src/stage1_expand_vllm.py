"""Stage 1: Fast vLLM Query Expansion & Multi-Event Decomposition (Qwen/Qwen2.5-7B-Instruct-AWQ)."""
import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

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
- "queries": список из 2–4 коротких поисковых запросов (4–12 слов). Если вопрос про интервал МЕЖДУ двумя событиями или СРАВНЕНИЕ двух объектов, ОБЯЗАТЕЛЬНО сделай отдельный запрос для события/объекта 1 и отдельный запрос для события/объекта 2!
Отвечай ТОЛЬКО валидным JSON."""


def build_user_msg(row) -> str:
    parts = [f"Дата вопроса: {row['asked_at']}", f"Формат: {row['answer_format']}"]
    if pd.notna(row.get("unit")) and str(row["unit"]).strip():
        parts.append(f"Единица: {row['unit']}")
    parts.append(f"Вопрос: {row['question']}")
    if pd.notna(row.get("options")) and str(row["options"]).strip():
        parts.append(f"Варианты: {row['options']}")
    return "\n".join(parts)


def parse_json_output(text: str, orig_q: str) -> dict:
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            decoded = str(obj.get("decoded") or orig_q).strip()
            queries = [str(q).strip() for q in (obj.get("queries") or []) if str(q).strip()][:4]
            if queries:
                return {"decoded": decoded, "queries": queries}
        except Exception:
            pass
    return {"decoded": orig_q, "queries": [orig_q]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("NTO_DATA_DIR", "./data")))
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NTO_WORK_DIR", "./work")))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--quantization", default="awq")
    args = ap.parse_args()

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.work_dir / "expanded_queries.jsonl"

    train_df = pd.read_csv(args.data_dir / "train.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")
    all_df = pd.concat([
        train_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="train"),
        test_df[["qid", "question", "asked_at", "answer_format", "unit", "options"]].assign(split="test"),
    ], ignore_index=True)

    done_qids = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_qids.add(json.loads(line)["qid"])

    todo = all_df[~all_df["qid"].isin(done_qids)].reset_index(drop=True)
    print(f"[Stage1] Total={len(all_df)}, Done={len(done_qids)}, Remaining={len(todo)}", flush=True)
    if len(todo) == 0:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = []
    for _, row in todo.iterrows():
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_user_msg(row)}]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    llm_kwargs = dict(
        model=args.model, dtype="half", max_model_len=2048,
        gpu_memory_utilization=0.88, enforce_eager=True, trust_remote_code=True,
    )
    if args.quantization and args.quantization != "none":
        llm_kwargs["quantization"] = args.quantization
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=220)

    outputs = llm.generate(prompts, sp)
    with open(out_path, "a", encoding="utf-8") as fout:
        for (_, row), out_obj in zip(todo.iterrows(), outputs):
            parsed = parse_json_output(out_obj.outputs[0].text, row["question"])
            rec = {
                "qid": row["qid"], "split": row["split"], "asked_at": row["asked_at"],
                "answer_format": row["answer_format"], "orig_q": row["question"],
                "decoded": parsed["decoded"], "queries": parsed["queries"],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Stage1] Completed {len(todo)} expansions in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
