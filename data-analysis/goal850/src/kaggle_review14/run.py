"""Use a frozen multilingual reader to score six classes on the mounted dataset."""
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"
OUT = Path("/kaggle/working")

TOPICS = """A — еда и напитки
B — обслуживание и персонал
C — цены и оплата
D — атмосфера и место
E — время и ожидание
F — без конкретики или другое"""

RUBRIC = """Выбирай тему по основной причине похвалы или жалобы. Когда в отзыве перечисляются несколько аспектов, учитывай наиболее конкретный и значимый эпизод. Жалоба на задержку, доставку или неполученный заказ относится к ожиданию, если суть в сроках или отсутствии заказа. Лишние позиции в чеке, возврат, переплата и соотношение цены и качества относятся к цене, когда это суть отзыва. Конкретное действие или отношение сотрудника относится к обслуживанию. Только общая рекомендация и общие впечатления без предметного аспекта относятся к варианту F."""


def input_directory():
    for path in (Path("/kaggle/input/nto-reviews-topic"),
                 Path("/kaggle/input/datasets/shukuku/nto-reviews-topic")):
        if (path / "train.csv").is_file() and (path / "test.csv").is_file():
            return path
    raise FileNotFoundError("The existing private reviews dataset is missing.")


def normalize(text):
    text = re.sub(r"\\n|\s+", " ", str(text)).strip()
    if len(text) > 1600:
        text = text[:1050] + " … " + text[-540:]
    return text.replace("<|", "‹").replace("|>", "›")


def make_prompt(text, detailed=False):
    task = "Выбери главную тему отзыва. Ответь одной буквой A, B, C, D, E или F."
    extended = "\n" + RUBRIC if detailed else ""
    return f"{task}\n{TOPICS}{extended}\n\nОтзыв:\n{text}"


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46", "transformers>=4.53,<5", "accelerate>=1.8"], check=True)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    data = input_directory()
    tr = pd.read_csv(data / "train.csv")
    te = pd.read_csv(data / "test.csv")
    assert len(tr) == 4000 and len(te) == 1600
    texts = pd.concat([tr.text, te.text], ignore_index=True).fillna("").map(normalize).tolist()
    y = tr.topic.to_numpy()
    fit, validation = next(StratifiedKFold(5, shuffle=True, random_state=537109).split(tr, y))
    print("devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)

    config = AutoConfig.from_pretrained(MODEL_ID)
    config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, config=config, torch_dtype=torch.float16, device_map={"": 0}
    ).eval()
    choices = [
        sorted({tokenizer.encode(form, add_special_tokens=False)[0]
                for form in (letter, " " + letter)
                if len(tokenizer.encode(form, add_special_tokens=False)) == 1})
        for letter in "ABCDEF"
    ]
    assert all(choices) and len({j for ids in choices for j in ids}) == sum(map(len, choices))

    @torch.inference_mode()
    def score(indexes, detailed):
        indexes = sorted(indexes, key=lambda ix: len(texts[ix]))
        for start in range(0, len(indexes), 8):
            batch = indexes[start:start + 8]
            prompts = []
            for i in batch:
                messages = [{"role": "user", "content": make_prompt(texts[i], detailed)}]
                prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False)
                prompts.append(prefix + "Ответ:")
            tokens = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            # Retain only the last position, because no continuation is generated.
            logits = model(**tokens, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            six = torch.stack([torch.logsumexp(logits[:, ids], dim=1) for ids in choices], dim=1)
            if not torch.isfinite(six).all():
                raise ValueError("Non-finite class logits.")
            yield batch, six.cpu().numpy()

    direct = np.full((len(texts), 6), np.nan, np.float32)
    detailed = direct.copy()
    for name, indexes, use_rubric, dest in (
        ("pilot", validation, False, direct),
        ("pilot_rubric", validation, True, detailed),
        ("fit_pool", fit, True, detailed),
        ("test_pool", range(len(tr), len(texts)), True, detailed),
    ):
        processed = 0
        for batch, values in score(indexes, use_rubric):
            dest[batch] = values
            processed += len(batch)
            if processed % 400 == 0:
                print(name, processed, "of", len(indexes), flush=True)
        if name.startswith("pilot"):
            print(name, "accuracy", float((dest[validation].argmax(axis=1) == y[validation]).mean()), flush=True)
        np.savez_compressed(OUT / "review14_logits.npz", ids=np.r_[tr.id.to_numpy(), te.id.to_numpy()],
                            direct=direct, detailed=detailed, validation=validation)


if __name__ == "__main__":
    main()
