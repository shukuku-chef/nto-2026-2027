"""5-Fold QLoRA fine-tuning of unsloth/Qwen3-14B-bnb-4bit on Task 10 (Review Topics), with per-fold Kaggle upload."""
import argparse
import gc
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "peft>=0.14", "bitsandbytes>=0.45", "transformers>=4.51", "accelerate>=1.5"
])

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"
OUT = Path("/content/working")
CLASSES = ["A", "B", "C", "D", "E", "F"]
SEED = 537109

PROMPT_PREFIX = """Определи главную тему отзыва о заведении и ответь одной буквой (A, B, C, D, E или F).
A: еда и напитки
B: обслуживание и персонал
C: цены
D: атмосфера и место
E: время и ожидание
F: без конкретики или другое

Отзыв:
"""


def find_file(name: str) -> Path:
    matches = glob.glob(f"/content/data/**/{name}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {name} in /content/data")
    return Path(matches[0])


def clean(text: str) -> str:
    text = re.sub(r"\\n|\s+", " ", str(text)).strip()
    if len(text) > 1000:
        text = text[:620] + " … " + text[-370:]
    return text.replace("<|", "‹").replace("|>", "›")


def build_ids(tokenizer, texts, max_len=256):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT_PREFIX + t}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Ответ:"
        for t in texts
    ]
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    for i, seq in enumerate(ids):
        if len(seq) > max_len:
            ids[i] = seq[:144] + seq[-(max_len - 144):]
    return ids


def push_out(msg: str, slug: str = "mrbaril/nto-ad-colab-outputs"):
    meta = {"title": "NTO AD Colab Outputs", "id": slug, "licenses": [{"name": "CC0-1.0"}]}
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    r = subprocess.run(
        ["kaggle", "datasets", "version", "-p", str(OUT), "-m", msg, "--dir-mode", "zip"],
        capture_output=True, text=True,
    )
    print(r.stdout, r.stderr, flush=True)
    if r.returncode != 0:
        r2 = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(OUT), "--dir-mode", "zip"],
            capture_output=True, text=True,
        )
        print(r2.stdout, r2.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--slug", type=str, default="mrbaril/nto-ad-colab-outputs")
    args = parser.parse_args()
    target_folds = [int(x) for x in args.folds.split(",") if x.strip()]

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("CUDA devices:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    tr = pd.read_csv(find_file("task10_train.csv"))
    te = pd.read_csv(find_file("task10_test.csv"))
    y = tr["topic"].to_numpy(dtype=np.int64)
    n_tr, n_te = len(tr), len(te)
    print(f"Loaded train={n_tr}, test={n_te}, target_folds={target_folds}", flush=True)

    all_texts = pd.concat([tr["text"], te["text"]], ignore_index=True).fillna("").map(clean).tolist()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    token_choices = [
        sorted({
            ids[0]
            for form in (letter, " " + letter)
            if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1
        })
        for letter in CLASSES
    ]
    assert all(token_choices)

    all_ids = build_ids(tokenizer, all_texts, max_len=256)
    test_indices = list(range(n_tr, n_tr + n_te))

    ckpt_path = OUT / "task10_qwen3_14b_oof_test.npz"
    if ckpt_path.exists():
        prev = np.load(ckpt_path, allow_pickle=False)
        oof_logits = prev["oof_logits"].copy()
        oof_filled = prev["oof_filled"].copy()
        test_logits_folds = prev["test_logits_folds"].copy()
        print(f"Resumed checkpoint: {oof_filled.sum()}/{n_tr} filled", flush=True)
    else:
        oof_logits = np.zeros((n_tr, 6), dtype=np.float32)
        test_logits_folds = np.zeros((5, n_te, 6), dtype=np.float32)
        oof_filled = np.zeros(n_tr, dtype=bool)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(tr, y))

    for fold in target_folds:
        tr_idx, va_idx = splits[fold]
        if oof_filled[va_idx].all():
            print(f"Fold {fold} already filled, skipping.", flush=True)
            continue

        f_start = time.time()
        print(f"\n========== FOLD {fold} ==========", flush=True)
        torch.manual_seed(SEED + fold)
        rng = np.random.default_rng(SEED + fold)

        config = AutoConfig.from_pretrained(MODEL_ID)
        if hasattr(config, "quantization_config") and isinstance(config.quantization_config, dict):
            config.quantization_config["bnb_4bit_compute_dtype"] = "float16"

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            config=config,
            device_map={"": 0},
            torch_dtype=torch.float16,
        )
        base_model.requires_grad_(False)
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)

        def forward_logits(batch_indices):
            batch = tokenizer.pad(
                {"input_ids": [all_ids[i] for i in batch_indices]},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(model.device)
            out = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            return torch.stack([torch.logsumexp(out[:, grp], dim=1) for grp in token_choices], dim=1)

        @torch.inference_mode()
        def predict_indices(indices, bs=8):
            model.eval()
            ordered = sorted(indices, key=lambda i: len(all_ids[i]))
            pos = {idx: k for k, idx in enumerate(indices)}
            out = np.empty((len(indices), 6), dtype=np.float32)
            for start in range(0, len(ordered), bs):
                chunk = ordered[start:start + bs]
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    lg = forward_logits(chunk)
                out[[pos[i] for i in chunk]] = lg.cpu().numpy()
            return out

        micro_bs = 4
        grad_accum = 4
        lr = 1.2e-4

        ordered_tr = np.asarray(sorted(tr_idx, key=lambda i: len(all_ids[i])))
        micro_batches = [ordered_tr[i:i + micro_bs] for i in range(0, len(ordered_tr), micro_bs)]
        n_mb = len(micro_batches)
        total_micro = int(round(n_mb * 1.5))  # 1.5 epochs = fast & prevents overfitting!
        total_opt_steps = math.ceil(total_micro / grad_accum)
        warmup_steps = max(1, int(0.10 * total_opt_steps))

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
        )
        scaler = torch.amp.GradScaler("cuda")

        best_acc = -1.0
        best_loss = 1e9
        best_va_logits = None
        best_state = None

        opt_step = 0
        global_micro = 0
        eval_points = {n_mb, total_micro}

        for ep in range(2):
            perm = rng.permutation(n_mb)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for b_idx in perm:
                if global_micro >= total_micro:
                    break
                global_micro += 1
                chunk = micro_batches[b_idx]
                targets = torch.tensor(y[chunk], dtype=torch.long, device=model.device)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    lg = forward_logits(chunk)
                    loss = F.cross_entropy(lg, targets, label_smoothing=0.03) / grad_accum
                scaler.scale(loss).backward()

                if global_micro % grad_accum == 0 or global_micro == total_micro:
                    opt_step += 1
                    if opt_step <= warmup_steps:
                        cur_lr = lr * opt_step / warmup_steps
                    else:
                        prog = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if global_micro in eval_points:
                    va_lg = predict_indices(va_idx, bs=8)
                    va_probs = torch.softmax(torch.from_numpy(va_lg), dim=1).numpy()
                    acc = accuracy_score(y[va_idx], va_lg.argmax(1))
                    ll = log_loss(y[va_idx], va_probs, labels=list(range(6)))
                    print(f"Fold {fold} micro={global_micro}/{total_micro} "
                          f"acc={acc:.5f} logloss={ll:.5f} elapsed={time.time()-f_start:.0f}s", flush=True)
                    if (acc > best_acc) or (acc == best_acc and ll < best_loss):
                        best_acc = acc
                        best_loss = ll
                        best_va_logits = va_lg.copy()
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                            if "lora_" in k
                        }
                    model.train()

        model.load_state_dict(best_state, strict=False)
        te_lg = predict_indices(test_indices, bs=8)

        oof_logits[va_idx] = best_va_logits
        oof_filled[va_idx] = True
        test_logits_folds[fold] = te_lg

        cur_oof_acc = accuracy_score(y[oof_filled], oof_logits[oof_filled].argmax(1))
        print(f"Fold {fold} DONE: best_acc={best_acc:.5f} best_ll={best_loss:.5f} | "
              f"cum_OOF_acc={cur_oof_acc:.5f} ({oof_filled.sum()}/{n_tr}) | total_time={time.time()-t0:.0f}s", flush=True)

        np.savez_compressed(
            ckpt_path,
            train_ids=tr["id"].to_numpy(),
            test_ids=te["id"].to_numpy(),
            oof_logits=oof_logits,
            oof_filled=oof_filled,
            test_logits_folds=test_logits_folds,
        )
        done_folds = [f for f in range(5) if oof_filled[splits[f][1]].all()]
        mean_test_logits = test_logits_folds[done_folds].mean(axis=0)
        pd.DataFrame({"id": te["id"], "topic": mean_test_logits.argmax(1)}).to_csv(
            OUT / "task10_qwen3_14b_sub.csv", index=False
        )
        push_out(f"Task10 Qwen3-14B fold {fold} (OOF={cur_oof_acc:.5f})", slug=args.slug)

        del model, base_model, optimizer, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
