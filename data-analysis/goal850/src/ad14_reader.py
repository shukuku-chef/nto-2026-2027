"""Score the semantic likelihood of advertising in official Telegram posts."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"
OUT = Path("/content")
AUDIT_IDS = ()

DEFINITION = """Классифицируй пост по его цели.
А — реклама, включая нативную. Пост продвигает товар, услугу, бизнес, коммерческое
мероприятие или сторонний канал, убеждает попробовать, купить, записаться или
подписаться, содержит партнёрское предложение либо выделенную интеграцию бренда.
Б — редакционный материал. Новость, мнение, обсуждение, отчёт, справка или
личный рассказ без функции продвижения.
Маркировка из текста удалена. Бесплатное предложение может продвигать продукт.
Само упоминание компании, цены, адреса или ссылки допускается в редакционном материале.
Оцени, есть ли рекламная составляющая в любом абзаце, в том числе в конце
публикации, даже если остальной текст информационный.
Ответь A (есть реклама) или B (редакционный материал)."""


def rows():
    url = "https://datanto.ru/storage/docs/doc-1794298301.zip"
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    assert sha256(raw).hexdigest() == "f903989d657ca4fbca17df2b699c888b11b20cda3c73bec43025961f3eac67a4"
    with ZipFile(BytesIO(raw)) as archive:
        return [pd.read_csv(archive.open(f"{name}.csv")) for name in ("train", "test")]


def clean(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) > 1680:
        text = text[:1050] + " … " + text[-620:]
    return text.replace("<|", "‹").replace("|>", "›")


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46",
                    "transformers>=4.53,<5", "accelerate>=1.8"], check=True)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tr, te = rows()
    assert len(tr) == 7418 and len(te) == 2209 and torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    config = AutoConfig.from_pretrained(MODEL_ID)
    config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, config=config, torch_dtype=torch.float16, device_map={"": 0}
    ).eval()
    choices = [
        sorted({ids[0] for form in (letter, " " + letter)
                if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1})
        for letter in ("A", "B")
    ]
    assert all(choices)

    @torch.inference_mode()
    def score(frame):
        x = frame.text.fillna("").map(clean).tolist()
        indexes = sorted(range(len(x)), key=lambda k: len(x[k]))
        output = np.empty(len(x), dtype=np.float32)
        for i in range(0, len(x), 6):
            batch = indexes[i:i + 6]
            prompts = []
            for j in batch:
                message = [{"role": "user", "content": DEFINITION + "\n\nПост:\n" + x[j]}]
                prompts.append(tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                                             enable_thinking=False) + "Ответ:")
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            raw = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            odds = torch.logsumexp(raw[:, choices[0]], dim=1) - torch.logsumexp(raw[:, choices[1]], dim=1)
            output[batch] = odds.cpu().numpy()
            if i % 300 == 0:
                print("Scored", i + len(batch), "of", len(x), flush=True)
        return output

    if AUDIT_IDS:
        audit = tr.loc[tr.id.isin(AUDIT_IDS)]
        assert len(audit) == len(AUDIT_IDS)
    else:
        groups = tr.text.fillna("").str.lower().str.replace(r"\W+", "", regex=True)
        _, selected = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=58219).split(tr, groups=groups))
        audit = tr.iloc[selected]
    measured = score(audit)
    print("AUC with original labels", roc_auc_score(audit.is_ad, measured), flush=True)
    np.savez_compressed(OUT / "ad14_pilot.npz", ids=audit.id.to_numpy(), raw=measured)
    prediction = score(te)
    np.savez_compressed(OUT / "ad14_all.npz", valid_ids=audit.id.to_numpy(), valid=measured,
                        test_ids=te.id.to_numpy(), test=prediction)


if __name__ == "__main__":
    main()
