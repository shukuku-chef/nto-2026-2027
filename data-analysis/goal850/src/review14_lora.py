"""Fit a small adapter to the six labels on one prespecified holdout."""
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
from sklearn.model_selection import StratifiedKFold

MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"
OUT = Path("/content")
CLASSES = "A B C D E F".split()
DESCRIPTION = """Выбери главную тему отзыва и ответь одной буквой.
A: еда и напитки. B: обслуживание и персонал. C: цены. D: атмосфера и место.
E: время и ожидание. F: без конкретики или другое.
Ориентируйся на основную причину похвалы или жалобы.
Отзыв:"""


def load_rows():
    url = "https://datanto.ru/storage/docs/doc-1794298311.zip"
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    assert sha256(raw).hexdigest() == "52dfb74a0aebe46a1baeca85ad3957a515e867942e602823ca41ea631aa88736"
    with ZipFile(BytesIO(raw)) as archive:
        return [pd.read_csv(archive.open(f"{name}.csv")) for name in ("train", "test")]


def clean(text):
    text = re.sub(r"\\n|\s+", " ", str(text)).strip()
    if len(text) > 1000:
        text = text[:620] + " … " + text[-370:]
    return text.replace("<|", "‹").replace("|>", "›")


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft>=0.16", "bitsandbytes>=0.46",
                    "transformers>=4.53,<5", "accelerate>=1.8"], check=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "A GPU runtime is needed."
    torch.manual_seed(537109)
    rng = np.random.default_rng(537109)
    tr, te = load_rows()
    y = tr.topic.to_numpy()
    a, b = next(StratifiedKFold(5, shuffle=True, random_state=537109).split(tr, y))
    texts = pd.concat([tr.text, te.text], ignore_index=True).fillna("").map(clean)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    config = AutoConfig.from_pretrained(MODEL_ID)
    config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, config=config, device_map={"": 0}, torch_dtype=torch.float16
    )
    # Keep the frozen embedding and output matrices in FP16. Upcasting either
    # matrix while the 4-bit model is resident exceeds the T4 memory budget.
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "o_proj"]
    ))
    model.print_trainable_parameters()
    token_choices = [
        sorted({ids[0] for form in (letter, " " + letter)
                if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1})
        for letter in CLASSES
    ]
    assert all(token_choices)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": DESCRIPTION + "\n" + text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False
        ) + "Ответ:"
        for text in texts
    ]
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    for i, sequence in enumerate(ids):
        if len(sequence) > 256:
            ids[i] = sequence[:144] + sequence[-112:]

    def logits(indices):
        f = tokenizer.pad({"input_ids": [ids[i] for i in indices]}, padding=True,
                          return_attention_mask=True, return_tensors="pt").to(model.device)
        out = model(**f, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return torch.stack([torch.logsumexp(out[:, group], dim=1) for group in token_choices], dim=1)

    @torch.inference_mode()
    def evaluate(indices):
        model.eval()
        indexes = sorted(indices, key=lambda i: len(ids[i]))
        output = np.empty((len(indices), len(CLASSES)), dtype=np.float32)
        positions = {x: i for i, x in enumerate(indices)}
        for j in range(0, len(indexes), 4):
            batch = indexes[j:j + 4]
            output[[positions[i] for i in batch]] = logits(batch).cpu().numpy()
        return output

    pre = evaluate(b)
    initial = float((pre.argmax(1) == y[b]).mean())
    print("untuned holdout accuracy", initial, flush=True)
    optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=7e-5)
    scaler = torch.amp.GradScaler("cuda")
    # Length grouping reduces padding while the batch order remains randomized.
    ordered = np.asarray(sorted(a, key=lambda i: len(ids[i])))
    batches = [ordered[i:i + 2] for i in range(0, len(ordered), 2)]
    best = initial
    accumulation = 8
    for step, k in enumerate(rng.permutation(len(batches)), start=1):
        model.train()
        indexes = batches[k]
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            p = logits(indexes)
            targets = torch.tensor(y[indexes], device=p.device)
            loss = torch.nn.functional.cross_entropy(p, targets, label_smoothing=.025)
        scaler.scale(loss / accumulation).backward()
        if step % accumulation == 0 or step == len(batches):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % 160 == 0:
            print("step", step, "/", len(batches), "loss", float(loss.detach()), flush=True)
        if step in (480, 960, len(batches)):
            valid = evaluate(b)
            accuracy = float((valid.argmax(1) == y[b]).mean())
            print("holdout", step, accuracy, flush=True)
            if accuracy > best:
                best = accuracy
                model.save_pretrained(OUT / "review14_adapter")
                np.savez_compressed(OUT / "review14_lora_latest.npz", validation=b, validation_logits=valid,
                                    train_ids=tr.id.to_numpy(), step=step)
    if best <= initial:
        return
    model.load_adapter(OUT / "review14_adapter", adapter_name="best")
    model.set_adapter("best")
    positive = evaluate(np.arange(len(tr), len(texts)))
    np.savez_compressed(OUT / "review14_lora_test.npz", test_ids=te.id.to_numpy(), logits=positive,
                        best_holdout=best)


if __name__ == "__main__":
    main()
