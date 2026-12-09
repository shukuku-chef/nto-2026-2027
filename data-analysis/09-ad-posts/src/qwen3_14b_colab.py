"""Multi-prompt Qwen3-14B-bnb-4bit zero-shot + metadata ad scorer for Task 09 (Telegram Ad Posts)."""
import glob
import re
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "bitsandbytes>=0.45", "transformers>=4.51", "accelerate>=1.5"
])

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"
OUT = Path("/kaggle/working")

PROMPT_1 = """Определи, является ли следующий пост в Telegram-канале рекламным (включая нативную рекламу, партнёрскую интеграцию, промокод, реферальную ссылку, рекламу другого Telegram-канала, бота, курса, сервиса, товара или мероприятия, даже если официальная маркировка рекламы удалена).
Обычные новости, обзоры без призыва купить/подписаться на спонсора, личные заметки автора и мемы — НЕ реклама.
Ответь строго одной буквой: Y (да, это реклама) или N (нет, это обычный пост)."""

PROMPT_2 = """Ты — эксперт-модератор рекламных размещений в Telegram. Оцени, оплачен ли или является ли рекламным/партнёрским данный пост (прямая реклама, нативная интеграция, взаимопиар другого канала, продвижение курса/вебинара/бота/магазина/скидки).
Не путай с обычными редакционными новостями и ссылками на источники новостей или собственный канал автора.
Ответь одной буквой: Y (рекламный пост) или N (нерекламный пост)."""

PROMPT_3 = """Проверь пост на скрытую или нативную рекламу в Telegram:
1. Есть ли призыв перейти по ссылке/в бот/на канал, воспользоваться промокодом, скидкой, записаться на курс/вебинар или купить продукт/услугу стороннего бренда?
2. Или это обычный информационный/развлекательный/авторский пост без рекламной интеграции?
Ответь одной буквой: Y (есть реклама или партнёрское продвижение) или N (рекламы нет)."""


def find_file(name: str) -> Path:
    matches = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {name} in /kaggle/input")
    return Path(matches[0])


def clean(text: str) -> str:
    text = re.sub(r"\\n|\s+", " ", str(text)).strip()
    if len(text) > 1600:
        text = text[:1050] + " … " + text[-540:]
    return text.replace("<|", "‹").replace("|>", "›")


def format_post(row):
    cat = row.get("channel_category", "")
    text = clean(row.get("text", ""))
    return f"Тематика канала: {cat}\nТекст поста:\n{text}"


def main():
    t0 = time.time()
    print("CUDA devices:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    tr = pd.read_csv(find_file("task09_train.csv"))
    te = pd.read_csv(find_file("task09_test.csv"))
    print(f"Loaded train={len(tr)}, test={len(te)}", flush=True)

    config = AutoConfig.from_pretrained(MODEL_ID)
    if hasattr(config, "quantization_config") and isinstance(config.quantization_config, dict):
        config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, config=config, torch_dtype=torch.float16, device_map={"": 0}
    ).eval()

    yes_ids = sorted({
        ids[0] for form in ("Y", " Y")
        if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1
    })
    no_ids = sorted({
        ids[0] for form in ("N", " N")
        if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1
    })
    assert yes_ids and no_ids
    print("yes_ids:", yes_ids, "no_ids:", no_ids, flush=True)

    @torch.inference_mode()
    def score_df(df, sys_prompt, bs=8, tag=""):
        items = [format_post(row) for _, row in df.iterrows()]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": sys_prompt + "\n\n" + it}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ) + "Ответ:"
            for it in items
        ]
        toks = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        for i, seq in enumerate(toks):
            if len(seq) > 512:
                toks[i] = seq[:320] + seq[-192:]
        order = sorted(range(len(toks)), key=lambda i: len(toks[i]))
        scores = np.empty(len(toks), dtype=np.float32)
        for start in range(0, len(order), bs):
            chunk = order[start:start + bs]
            batch = tokenizer.pad(
                {"input_ids": [toks[i] for i in chunk]},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lg = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            ly = torch.logsumexp(lg[:, yes_ids], dim=1)
            ln = torch.logsumexp(lg[:, no_ids], dim=1)
            scores[chunk] = (ly - ln).cpu().numpy()
            if (start // bs) % 50 == 0:
                print(f"{tag}: {min(start + bs, len(order))}/{len(order)} ({time.time()-t0:.0f}s)", flush=True)
        return scores

    # Score ALL test posts with all 3 prompts, plus ALL train posts with prompt 1 for calibration & PU stacking!
    te_p1 = score_df(te, PROMPT_1, bs=8, tag="test_p1")
    te_p2 = score_df(te, PROMPT_2, bs=8, tag="test_p2")
    te_p3 = score_df(te, PROMPT_3, bs=8, tag="test_p3")
    np.savez_compressed(
        OUT / "task09_qwen3_14b_test.npz",
        test_ids=te["id"].to_numpy(),
        te_p1=te_p1,
        te_p2=te_p2,
        te_p3=te_p3,
    )
    print(f"Saved test logits in {time.time()-t0:.0f}s", flush=True)

    tr_p1 = score_df(tr, PROMPT_1, bs=8, tag="train_p1")
    np.savez_compressed(
        OUT / "task09_qwen3_14b_all.npz",
        train_ids=tr["id"].to_numpy(),
        test_ids=te["id"].to_numpy(),
        tr_p1=tr_p1,
        te_p1=te_p1,
        te_p2=te_p2,
        te_p3=te_p3,
    )
    from sklearn.metrics import roc_auc_score
    print(f"Train marked-vs-unmarked AUC (prompt1): {roc_auc_score(tr['is_ad'], tr_p1):.5f}", flush=True)
    print(f"DONE total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
