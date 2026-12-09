"""Fast local Structured LLM Reader via Ollama /api/chat with native JSON mode + Python date/math verifier."""
from __future__ import annotations

import argparse
import ast
import datetime
import gzip
import json
import operator
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import (
    RUNS_DIR,
    evaluate_predictions,
    load_corpus,
    load_test,
    load_train,
    validate_submission_csv,
    write_submission,
)

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = """Ты — высокоточный аналитик архива городских новостей Нижегородской области (2024–2026). Пиши reasoning СТРОГО НА РУССКОМ ЯЗЫКЕ!
Тебе дан вопрос, дата вопроса (asked_at), формат ответа (answer_format), единица измерения (unit), варианты (options) и до 10 постов из архива (все строго не позже asked_at), отсортированных ХРОНОЛОГИЧЕСКИ от старых к новым.

СТРОГИЕ ПРАВИЛА:
1. Отвечай ТОЛЬКО на основании приведённых постов на дату asked_at. Постов позже asked_at не существует.
2. "no_info" ставь ТОЛЬКО в редком случае (<2% вопросов), когда в приведённых постах вообще НЕТ информации о нужном объекте/событии. Если посты по теме есть — внимательно прочитай все числа, даты и детали и дай точный ответ!
3. Различай ФАКТ и ПЛАН/ОБЕЩАНИЕ:
   - format="status":
     * "done" — ТОЛЬКО если есть пост до asked_at, прямо подтверждающий выполнение/открытие/принятие.
     * "promised" — запланировано/обещано/объявлено, но подтверждения выполнения до asked_at нет (даже если плановый срок уже прошёл!).
     * "postponed" — в постах до asked_at прямо сообщается о переносе сроков на новую дату.
     * "cancelled" — в постах до asked_at прямо сообщается об отмене/отказе.
   - format="yesno": "yes", "no", "promised" (если событие только обещано/запланировано, без подтверждения выполнения и без явного опровержения) или "no_info". Внимательно сверяй числа и детали в вопросе (например, «каждые полчаса» vs «каждые 15 минут» -> это "no"!).
   - format="choice": строго одна буква "a", "b", "c" или "d" (или "no_info"). Внимательно сверь букву выбранного варианта с текстом в options!
   - format="date": строго "YYYY-MM-DD" (или "promised", "no_info").
     * «Когда впервые написали / сообщили / появилось...» -> ВСЕГДА ДАТА (date=YYYY-MM-DD) самого раннего поста об этом! НИКОГДА не отвечай "promised" и не подставляй дату будущего события из текста!
     * «На какую дату назначили / планируют...» -> объявленная дата (может быть > asked_at).
     * Если вопрос в прошедшем времени («Какого числа открыли / пустили / состоялся...»), а до asked_at есть только обещание/план без подтверждения факта — отвечай "promised"!
   - format="number": число с точкой без единиц (переведённое в указанную unit!).
     * Интервалы времени (дней, полных месяцев, месяцев, лет): ОБЯЗАТЕЛЬНО задай calc_type ("date_diff_days", "date_diff_full_months", "date_diff_months", "date_diff_years") и точные date_start, date_end (YYYY-MM-DD) — Python вычислит точно!
       - «от/до новости / известия / сообщения о X» -> ДАТА ПУБЛИКАЦИИ первого поста об X (date=...), а НЕ дата будущего события внутри текста!
       - «от/до события / дня / объявленной даты X» -> дата самого события из текста (или дата поста, если дата события не названа).
     * Арифметика (разность, сумма, %, умножение): задай calc_type="python_expr" и выражение в python_expr (например "(350 - 200) / 200 * 100").
4. "evidence": до 5 целых post_id из приведённых постов, подтверждающих ответ (лучшие первыми; при 2 событиях — оба события).
5. "confidence": честная вероятность правильности от 0.0 до 1.0.

Верни СТРОГО валидный JSON без лишнего текста (поле reasoning — кратко, 1–2 предложения на русском!):
{"calc_type": "direct|date_diff_days|date_diff_full_months|date_diff_months|date_diff_years|python_expr", "date_start": null, "date_end": null, "python_expr": null, "answer": "...", "evidence": [12345], "confidence": 0.9, "reasoning": "1-2 предложения на русском"}"""

SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_expr(expr: str) -> float | None:
    try:
        expr = expr.replace(",", ".").strip()
        node = ast.parse(expr, mode="eval").body

        def _eval(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS:
                return SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS:
                return SAFE_OPS[type(n.op)](_eval(n.operand))
            raise ValueError("unsafe")

        val = _eval(node)
        if val != val or abs(val) == float("inf"):
            return None
        return val
    except Exception:
        return None


def compute_verified_answer(obj: dict, fmt: str, unit: str, options_str: str = "") -> str:
    import submission as official_submission

    raw_ans = str(obj.get("answer", "")).strip()
    low = raw_ans.lower()
    if low in ("no_info", "promised", "postponed", "cancelled", "done", "skip"):
        ans = low
    elif fmt == "number":
        ctype = str(obj.get("calc_type") or "direct").strip().lower()
        d1_s = obj.get("date_start")
        d2_s = obj.get("date_end")
        ans = ""
        if ctype.startswith("date_diff") and d1_s and d2_s:
            try:
                d1 = datetime.date.fromisoformat(str(d1_s)[:10])
                d2 = datetime.date.fromisoformat(str(d2_s)[:10])
                if d2 < d1:
                    d1, d2 = d2, d1
                if ctype == "date_diff_days" or "дней" in unit or "суток" in unit:
                    ans = str((d2 - d1).days)
                elif ctype in ("date_diff_full_months", "date_diff_months") or "месяц" in unit:
                    m = (d2.year - d1.year) * 12 + (d2.month - d1.month) - (1 if d2.day < d1.day else 0)
                    ans = str(max(0, m))
                elif ctype == "date_diff_years" or "лет" in unit or "год" in unit:
                    y = (d2.year - d1.year) - (1 if (d2.month, d2.day) < (d1.month, d1.day) else 0)
                    ans = str(max(0, y))
            except Exception:
                pass
        if not ans and ctype == "python_expr" and obj.get("python_expr"):
            val = safe_eval_expr(str(obj["python_expr"]))
            if val is not None:
                ans = str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{val:.4f}".rstrip("0").rstrip(".")
        if not ans:
            m = re.search(r"[+-]?\d+(?:[.,]\d+)?", raw_ans.replace(" ", ""))
            ans = m.group(0).replace(",", ".") if m else ("no_info" if ("нет инф" in low or not raw_ans) else "skip")
    elif fmt == "choice":
        m = re.search(r"^\s*([a-d])(?:\)|\b|$)", low)
        if m:
            ans = m.group(1)
        else:
            # Match raw_ans text against parsed options list!
            ans = ""
            try:
                opts = json.loads(options_str) if options_str and options_str != "nan" else []
            except Exception:
                opts = []
            if opts and low:
                best_l, best_sc = "", 0
                for o in opts:
                    ol = str(o).lower()
                    lm = re.match(r"\s*([a-d])\)", ol)
                    if not lm:
                        continue
                    letter = lm.group(1)
                    body = ol[lm.end():].strip()
                    if low in body or body in low:
                        ans = letter
                        break
                    overlap = len(set(re.findall(r"[а-яёa-z0-9]+", low)) & set(re.findall(r"[а-яёa-z0-9]+", body)))
                    if overlap > best_sc:
                        best_sc = overlap
                        best_l = letter
                if not ans and best_l:
                    ans = best_l
            if not ans:
                m2 = re.search(r"\b([a-d])\b", low)
                ans = m2.group(1) if m2 else "skip"
    elif fmt == "status":
        if any(k in low for k in ("отмен", "отказ", "cancel")):
            ans = "cancelled"
        elif any(k in low for k in ("перенес", "сдвин", "отлож", "postpon")):
            ans = "postponed"
        elif any(k in low for k in ("не заверш", "нет подтвержд", "нет доказ", "нет прям", "обещан", "запланир", "пока нет", "no", "нет")):
            ans = "promised"
        elif any(k in low for k in ("done", "yes", "да", "заверш", "открыт", "принят", "выполн")):
            ans = "done"
        else:
            ans = "promised"
    elif fmt == "yesno":
        if low in ("yes", "да") or low.startswith("да,") or low.startswith("да "):
            ans = "yes"
        elif "нет инф" in low or "неизвестн" in low:
            ans = "no_info"
        elif "обещан" in low or "запланир" in low:
            ans = "promised"
        elif low in ("no", "нет") or low.startswith("нет"):
            ans = "no"
        else:
            ans = "skip"
    elif fmt == "date":
        m = re.search(r"\d{4}-\d{2}-\d{2}", raw_ans)
        ans = m.group(0) if m else ("promised" if "обещан" in low else ("no_info" if not raw_ans else "skip"))
    else:
        ans = low

    if not official_submission.valid_answer(ans, fmt):
        ans = "skip"
    return ans


def select_context(cands: list[dict], max_posts: int = 10) -> list[dict]:
    selected = []
    seen = set()
    for c in cands[:min(6, max_posts)]:
        if c["post_id"] not in seen:
            selected.append(c)
            seen.add(c["post_id"])
    # Ensure diverse sub-query coverage (prefer ce_subs from BGE-Reranker-v2-M3!)
    sub_keys = sorted({k for c in cands for k in (c.get("ce_subs") or {}).keys()})
    for sk in sub_keys:
        if len(selected) >= max_posts:
            break
        sub_s = sorted(cands, key=lambda c: -(c.get("ce_subs") or {}).get(sk, -99.0))
        added = 0
        for c in sub_s:
            if len(selected) >= max_posts:
                break
            if c["post_id"] not in seen:
                selected.append(c)
                seen.add(c["post_id"])
                added += 1
            if added >= 2:
                break
    for c in cands:
        if len(selected) >= max_posts:
            break
        if c["post_id"] not in seen:
            selected.append(c)
            seen.add(c["post_id"])
    selected = selected[:max_posts]
    selected.sort(key=lambda c: (c["date"], c["post_id"]))
    return selected


def build_user_prompt(rec: dict, row: dict, text_map: dict[int, str], max_posts: int = 10, max_chars: int = 800) -> str:
    ctx_posts = select_context(rec["candidates"], max_posts=max_posts)
    top4_pids = {c["post_id"] for c in rec["candidates"][:4]}
    lines = [
        f"Дата вопроса (asked_at): {row['asked_at']}",
        f"Формат ответа (answer_format): {row['answer_format']}",
    ]
    unit = str(row.get("unit") or "").strip()
    if unit and unit != "nan":
        lines.append(f"Единица измерения (unit): {unit}")
    opts = str(row.get("options") or "").strip()
    if opts and opts != "nan":
        lines.append(f"Варианты (options): {opts}")
    lines.append(f"Вопрос: {row['question']}")
    if rec.get("decoded") and rec["decoded"] != row["question"]:
        lines.append(f"Пояснение сущностей: {rec['decoded']}")
    lines.append("\nПосты архива (хронологически, все <= asked_at):")
    for p in ctx_posts:
        pid = p["post_id"]
        lim = max(max_chars, 1000) if pid in top4_pids else min(max_chars, 550)
        txt = text_map.get(pid, "")[:lim].replace("\n", " ")
        lines.append(f"[post_id={pid} | date={p['date']} | {p['channel']}] {txt}")
    return "\n".join(lines)


def call_ollama(user_msg: str, model: str, num_ctx: int = 4096, think: bool = False, num_predict: int = 450) -> dict:
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": num_ctx},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if "qwen3" in model.lower():
        body["think"] = think
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(OLLAMA_CHAT_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["message"]["content"]
    return json.loads(txt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cands", type=Path, default=RUNS_DIR / "from_colab" / "candidates_reranked.jsonl")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--max-posts", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=800)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=450)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--test-first", action="store_true")
    parser.add_argument("--split", choices=["all", "test", "train"], default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "stage3" / "preds_qwen3_8b_v2.jsonl")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus()
    text_map = dict(zip(corpus["post_id"].values.astype(int), corpus["text"].fillna("").tolist()))
    train_df = load_train()
    test_df = load_test()
    row_map = {r["qid"]: dict(r) for _, r in train_df.iterrows()}
    row_map.update({r["qid"]: dict(r) for _, r in test_df.iterrows()})

    records = []
    opener = gzip.open if str(args.cands).endswith(".gz") else open
    with opener(args.cands, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if args.split == "all" or rec["split"] == args.split:
                    records.append(rec)
    if args.test_first:
        records.sort(key=lambda r: 0 if r["split"] == "test" else 1)
    if args.limit > 0:
        records = records[: args.limit]

    preds = {}
    if args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d.get("answer") == "skip" and not str(d.get("reasoning", "")).strip():
                        continue
                    preds[d["qid"]] = d
        print(f"[OllamaReader] Resuming: {len(preds)}/{len(records)} valid already done.")

    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as fout:
        for rec in tqdm(records, desc=f"Read ({args.model})"):
            qid = rec["qid"]
            if qid in preds:
                continue
            row = row_map[qid]
            unit = "" if pd.isna(row.get("unit")) else str(row["unit"])
            cand_pids = [c["post_id"] for c in rec["candidates"]]
            valid_pids = set(cand_pids)

            prompt = build_user_prompt(rec, row, text_map, max_posts=args.max_posts, max_chars=args.max_chars)
            obj = None
            for attempt in range(3):
                try:
                    obj = call_ollama(prompt, args.model, num_ctx=args.num_ctx, think=args.think, num_predict=args.num_predict)
                    break
                except Exception as e:
                    if attempt < 2:
                        time.sleep(5)
                    else:
                        obj = {"answer": "skip", "evidence": [], "confidence": 0.0, "error": str(e)}

            opts_s = "" if pd.isna(row.get("options")) else str(row["options"])
            ans = compute_verified_answer(obj, rec["answer_format"], unit, options_str=opts_s)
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
                for pid in cand_pids:
                    if len(ev_clean) >= 5:
                        break
                    if pid not in ev_clean:
                        ev_clean.append(pid)
            else:
                ev_clean = []

            res = {
                "qid": qid,
                "split": rec["split"],
                "answer": ans,
                "raw_answer": str(obj.get("answer", "")),
                "evidence": ev_clean[:5],
                "llm_evidence": [int(x) for x in ev_raw if str(x).isdigit()],
                "confidence": float(obj.get("confidence", 0.5) or 0.5),
                "calc_type": obj.get("calc_type"),
                "date_start": obj.get("date_start"),
                "date_end": obj.get("date_end"),
                "python_expr": obj.get("python_expr"),
                "reasoning": obj.get("reasoning", ""),
            }
            preds[qid] = res
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"[OllamaReader] Finished in {time.time() - t0:.1f}s")

    train_qids = [q for q in train_df["qid"].tolist() if q in preds]
    if train_qids:
        evaluate_predictions({q: preds[q] for q in train_qids}, subset=(len(train_qids) < len(train_df)))

    test_qids = test_df["qid"].tolist()
    if all(q in preds for q in test_qids):
        sub_path = args.out.with_suffix(".test.csv")
        write_submission(preds, test_qids, sub_path)
        ok = validate_submission_csv(sub_path, is_test=True)
        print(f"[OllamaReader] Saved test submission {sub_path} (valid={ok})")


if __name__ == "__main__":
    main()
