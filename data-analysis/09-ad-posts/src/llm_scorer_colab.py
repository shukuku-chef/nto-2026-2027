"""
Задача 09 (GPU-этап для Colab/Kaggle): Zero-shot LLM-оценщик рекламы (Qwen3)
============================================================================

Зачем нужен этот этап:
  Обучающая выборка размечена только по явной маркировке рекламы, а тестовая —
  ИИ-экспертом (включая нативную и скрытую рекламу без маркировки).
  Zero-shot LLM читает пост целиком и оценивает вероятность скрытой рекламы
  по разности логитов токенов "Y" и "N" (log P("Y") - log P("N")) усреднённо
  по 3 разным формулировкам промпта.

Выход:
  Сохраняет файл `task09_llm_scores.npz` (массивы `ids` и `raw`), который затем
  передаётся в `src/solution.py --llm-scores task09_llm_scores.npz`.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"  # Можно заменить на unsloth/Qwen3-4B-Instruct-2507-bnb-4bit

PROMPTS = [
    (
        "Определи, является ли следующий пост в Telegram-канале рекламным "
        "(включая нативную рекламу, партнёрскую интеграцию, промокод, реферальную ссылку, "
        "рекламу другого канала, бота, курса, сервиса или товара, даже без маркировки). "
        "Обычные новости, обзоры без призыва купить и личные заметки — НЕ реклама. "
        "Ответь строго одной буквой: Y или N."
    ),
    (
        "Ты — эксперт-модератор рекламных размещений в Telegram. Оцени, является ли "
        "данный пост рекламным или партнёрским (прямая реклама, нативная интеграция, "
        "взаимопиар, продвижение курса/бота/магазина/скидки). "
        "Ответь одной буквой: Y (реклама) или N (не реклама)."
    ),
    (
        "Проверь пост на скрытую или нативную рекламу в Telegram: "
        "есть ли призыв перейти по ссылке/в бот/на канал, воспользоваться промокодом, "
        "скидкой, записаться на курс или купить продукт стороннего бренда? "
        "Ответь одной буквой: Y или N."
    ),
]


def format_post(row) -> str:
    text = re.sub(r"\\n|\s+", " ", str(row.get("text", ""))).strip()
    if len(text) > 1600:
        text = text[:1050] + " … " + text[-540:]
    return f"Тематика канала: {row.get('channel_category', '')}\nТекст поста:\n{text}"


@torch.inference_mode()
def score_with_prompt(model, tokenizer, df: pd.DataFrame, sys_prompt: str, yes_ids, no_ids, batch_size: int = 8) -> np.ndarray:
    """Возвращает log P(Y) - log P(N) для каждой строки df."""
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": sys_prompt + "\n\n" + format_post(row)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Ответ:"
        for _, row in df.iterrows()
    ]
    scores = np.empty(len(prompts), dtype=np.float32)
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        logits = model(**batch).logits[:, -1, :].float()
        y_logit = torch.logsumexp(logits[:, yes_ids], dim=-1)
        n_logit = torch.logsumexp(logits[:, no_ids], dim=-1)
        scores[start : start + len(logits)] = (y_logit - n_logit).cpu().numpy()
    return scores


def main():
    test = pd.read_csv(Path("test.csv"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto").eval()

    yes_ids = sorted({ids[0] for s in ("Y", " Y") if len(ids := tokenizer.encode(s, add_special_tokens=False)) == 1})
    no_ids = sorted({ids[0] for s in ("N", " N") if len(ids := tokenizer.encode(s, add_special_tokens=False)) == 1})

    all_scores = [score_with_prompt(model, tokenizer, test, p, yes_ids, no_ids) for p in PROMPTS]
    mean_score = np.mean(all_scores, axis=0)
    np.savez_compressed("task09_llm_scores.npz", ids=test["id"].to_numpy(), raw=mean_score)
    print("Сохранено: task09_llm_scores.npz")


if __name__ == "__main__":
    main()
