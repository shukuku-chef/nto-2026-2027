import os
"""Colab Stage 3: Structured 14B LLM Reader (Qwen2.5-14B-Instruct or Qwen3-14B, 4-bit) with Python date/math verifier."""
import argparse
import ast
import datetime
import gzip
import json
import operator
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DATA_DIR = Path(os.environ.get("NTO_DATA_DIR", "./data"))
WORK_DIR = Path(os.environ.get("NTO_WORK_DIR", "./work"))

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
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval_expr(expr: str):
    try:
        node = ast.parse(expr.replace(",", ".").strip(), mode="eval").body
        def _ev(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return float(n.value)
            if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_ev(n.left), _ev(n.right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_ev(n.operand))
            raise ValueError("unsafe")
        v = _ev(node)
        return None if (v != v or abs(v) == float("inf")) else v
    except Exception:
        return None


def open_candidates():
    gz = WORK_DIR / "candidates_reranked.jsonl.gz"
    plain = WORK_DIR / "candidates_reranked.jsonl"
    if gz.exists():
        return gzip.open(gz, "rt", encoding="utf-8")
    if plain.exists():
        return open(plain, "r", encoding="utf-8")
    raise FileNotFoundError(f"Neither {gz} nor {plain} found")


def compute_verified_answer(obj: dict, fmt: str, unit: str, options_str: str = "") -> str:
    if str(DATA_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_DIR))
    import submission as official_submission

    raw_ans = str(obj.get("answer", "")).strip()
    low = raw_ans.lower()
    if low in ("no_info", "promised", "postponed", "cancelled", "done", "skip"):
        ans = low
    elif fmt == "number":
        ctype = str(obj.get("calc_type") or "direct").strip().lower()
        d1_s, d2_s = obj.get("date_start"), obj.get("date_end")
        ans = ""
        if ctype.startswith("date_diff") and d1_s and d2_s:
            try:
                d1 = datetime.date.fromisoformat(str(d1_s)[:10])
                d2 = datetime.date.fromisoformat(str(d2_s)[:10])
                if d2 < d1: d1, d2 = d2, d1
                if ctype == "date_diff_days" or "дней" in unit or "суток" in unit:
                    ans = str((d2 - d1).days)
                elif ctype in ("date_diff_full_months", "date_diff_months") or "месяц" in unit:
                    ans = str(max(0, (d2.year - d1.year) * 12 + (d2.month - d1.month) - (1 if d2.day < d1.day else 0)))
                elif ctype == "date_diff_years" or "лет" in unit or "год" in unit:
                    ans = str(max(0, (d2.year - d1.year) - (1 if (d2.month, d2.day) < (d1.month, d1.day) else 0)))
            except Exception:
                pass
        if not ans and ctype == "python_expr" and obj.get("python_expr"):
            v = safe_eval_expr(str(obj["python_expr"]))
            if v is not None:
                ans = str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.4f}".rstrip("0").rstrip(".")
        if not ans:
            m = re.search(r"[+-]?\d+(?:[.,]\d+)?", raw_ans.replace(" ", ""))
            ans = m.group(0).replace(",", ".") if m else ("no_info" if ("нет инф" in low or not raw_ans) else "skip")
    elif fmt == "choice":
        m = re.search(r"^\s*([a-d])(?:\)|\b|$)", low)
        if m:
            ans = m.group(1)
        else:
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
    selected, seen = [], set()
    top_main = min(6, max_posts)
    for c in cands[:top_main]:
        if c["post_id"] not in seen:
            selected.append(c); seen.add(c["post_id"])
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
                selected.append(c); seen.add(c["post_id"]); added += 1
            if added >= 2:
                break
    for c in cands:
        if len(selected) >= max_posts:
            break
        if c["post_id"] not in seen:
            selected.append(c); seen.add(c["post_id"])
    selected = selected[:max_posts]
    selected.sort(key=lambda c: (c["date"], c["post_id"]))
    return selected


def build_prompt(rec, row, text_map, max_posts=10, max_chars=800):
    ctx = select_context(rec["candidates"], max_posts=max_posts)
    top4_pids = {c["post_id"] for c in rec["candidates"][:4]}
    lines = [f"Дата вопроса (asked_at): {row['asked_at']}", f"Формат ответа (answer_format): {row['answer_format']}"]
    unit = str(row.get("unit") or "").strip()
    if unit and unit != "nan": lines.append(f"Единица измерения (unit): {unit}")
    opts = str(row.get("options") or "").strip()
    if opts and opts != "nan": lines.append(f"Варианты (options): {opts}")
    lines.append(f"Вопрос: {row['question']}")
    if rec.get("decoded") and rec["decoded"] != row["question"]:
        lines.append(f"Пояснение сущностей: {rec['decoded']}")
    lines.append("\nПосты архива (хронологически, все <= asked_at):")
    for p in ctx:
        pid = p["post_id"]
        lim = max(max_chars, 1000) if pid in top4_pids else min(max_chars, 550)
        txt = text_map.get(pid, "")[:lim].replace("\n", " ")
        lines.append(f"[post_id={pid} | date={p['date']} | {p['channel']}] {txt}")
    return "\n".join(lines)


def parse_llm_json(raw: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try: return json.loads(m.group(0))
        except Exception: pass
    ans_m = re.search(r'"answer"\s*:\s*"([^"]+)"', cleaned)
    ev_m = re.search(r'"evidence"\s*:\s*\[([^\]]*)\]', cleaned)
    conf_m = re.search(r'"confidence"\s*:\s*([0-9.]+)', cleaned)
    ev = [int(x) for x in re.findall(r"\d+", ev_m.group(1))] if ev_m else []
    return {"answer": ans_m.group(1) if ans_m else "skip", "evidence": ev[:5], "confidence": float(conf_m.group(1)) if conf_m else 0.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--tag", default="qwen25_14b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-posts", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    corpus = pd.read_parquet(DATA_DIR / "corpus.parquet", columns=["post_id", "text"])
    text_map = dict(zip(corpus["post_id"].values.astype(int), corpus["text"].fillna("").tolist()))
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    row_map = {r["qid"]: dict(r) for _, r in train_df.iterrows()}
    row_map.update({r["qid"]: dict(r) for _, r in test_df.iterrows()})

    items = []
    with gzip.open(WORK_DIR / "candidates_reranked.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            qid = rec["qid"]
            row = row_map[qid]
            unit = "" if pd.isna(row.get("unit")) else str(row["unit"])
            items.append({
                "qid": qid, "split": rec["split"], "answer_format": rec["answer_format"], "unit": unit,
                "cand_pids": [c["post_id"] for c in rec["candidates"]],
                "user_prompt": build_prompt(rec, row, text_map, max_posts=args.max_posts),
            })

    out_jsonl = WORK_DIR / f"preds_{args.tag}.jsonl"
    preds = {}
    if out_jsonl.exists():
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    preds[d["qid"]] = d
    todo = [it for it in items if it["qid"] not in preds]
    print(f"[Stage3:{args.tag}] Done={len(preds)}/{len(items)}, remaining={len(todo)}", flush=True)

    if todo:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb_cfg, device_map="auto", torch_dtype=torch.float16
        )
        model.eval()
        print(f"[Stage3:{args.tag}] Loaded {args.model} in {time.time() - t0:.1f}s", flush=True)

        prompts = []
        for it in todo:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["user_prompt"]}]
            try:
                ps = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                ps = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(ps)

        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        t_gen = time.time()
        bs = args.batch_size
        with open(out_jsonl, "a", encoding="utf-8") as fout, torch.inference_mode():
            for s in range(0, len(order), bs):
                b_idxs = order[s : s + bs]
                enc = tokenizer([prompts[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                gen_texts = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
                for idx, raw_txt in zip(b_idxs, gen_texts):
                    it = todo[idx]
                    obj = parse_llm_json(raw_txt)
                    ans = compute_verified_answer(obj, it["answer_format"], it["unit"])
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
                done = min(s + bs, len(order))
                if (s // bs) % 10 == 0 or done == len(order):
                    el = time.time() - t_gen
                    print(f"  read {done}/{len(order)} ({done/max(el,1e-3):.2f} q/s, {el:.1f}s)", flush=True)

    # Evaluate on train + validate test CSV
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
