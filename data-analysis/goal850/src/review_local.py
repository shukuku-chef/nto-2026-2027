"""Fit a compact review reader and compare it with the accepted ensemble."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from review14_lora import CLASSES, DESCRIPTION, clean
from review_evaluate import HERE, designs, inputs, stable_pred


def fit_fold(source, tokens, a, b, y, epochs, seed, batch_size, checkpointing, reverse_examples=None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    tokenizer, ids, token_groups = tokens
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    base = AutoModelForCausalLM.from_pretrained(source, local_files_only=True,
                                               dtype=torch.bfloat16, attn_implementation="sdpa",
                                               low_cpu_mem_usage=True, device_map={"": 0})
    base.requires_grad_(False)
    if checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
                                           target_modules=["q_proj", "v_proj", "o_proj", "down_proj"]))
    model.print_trainable_parameters()
    selected_tokens = sorted({j for group in token_groups for j in group})
    positions = [[selected_tokens.index(j) for j in group] for group in token_groups]
    output = base.lm_head.weight[selected_tokens].detach()

    def logits(indexes):
        batch = tokenizer.pad({"input_ids": [ids[i] for i in indexes]}, padding=True,
                              return_tensors="pt", return_attention_mask=True).to("cuda")
        hidden = base.model(**batch, use_cache=False).last_hidden_state[:, -1]
        values = F.linear(hidden, output).float()
        return torch.stack([torch.logsumexp(values[:, columns], dim=1) for columns in positions], dim=1)

    @torch.inference_mode()
    def evaluate(indices):
        model.eval()
        sequence = np.argsort([len(ids[i]) for i in indices])
        output = np.empty((len(indices), len(token_groups)), np.float32)
        inference_batch = 4 * batch_size
        for start in range(0, len(indices), inference_batch):
            take = sequence[start:start + inference_batch]
            output[take] = logits(indices[take]).cpu().numpy()
        return output

    trainable = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=.02)
    ordered = np.asarray(sorted(a, key=lambda i: len(ids[i])))
    micro_batches = [ordered[k:k + batch_size] for k in range(0, len(ordered), batch_size)]
    accumulation = 16 // batch_size
    updates = epochs * ((len(micro_batches) + accumulation - 1) // accumulation)
    warmup = max(1, updates // 12)

    def learning_rate(j):
        return min(1., (j + 1) / warmup) * (1. - .75 * max(0, j - warmup) / updates)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate)
    reading = evaluate(b)
    print("untuned", round((reading.argmax(1) == y[b]).mean(), 6), flush=True)
    started = time.monotonic()
    for epoch in range(epochs):
        model.train()
        for j, i in enumerate(order.permutation(len(micro_batches)), start=1):
            batch = micro_batches[i]
            label = torch.as_tensor(y[batch], device="cuda")
            scores = logits(batch)
            if reverse_examples is not None:
                # Align the swapped option labels before computing the training loss.
                scores = (scores + logits(reverse_examples[batch]).flip(dims=(1,))) / 2
            loss = F.cross_entropy(scores, label, label_smoothing=.025)
            (loss / accumulation).backward()
            if j % accumulation == 0 or j == len(micro_batches):
                torch.nn.utils.clip_grad_norm_(trainable, 1.)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if j == 1 or j % 120 == 0:
                print("epoch", epoch + 1, "step", j, "/", len(micro_batches), "loss", round(loss.item(), 4),
                      "seconds", round(time.monotonic() - started, 1), flush=True)
        reading = evaluate(b)
        print("epoch", epoch + 1, "validation accuracy", round((reading.argmax(1) == y[b]).mean(), 6), flush=True)
    return evaluate, reading


def main(source, folds, epochs, batch_size, checkpointing):
    from transformers import AutoTokenizer

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(torch.cuda.get_device_name(), "allocated", round(torch.cuda.mem_get_info()[0] / 2**30, 2), "GiB free", flush=True)
    train, test, sample = inputs(10)
    full = pd.concat([train, test], ignore_index=True)
    y = train.topic.to_numpy()
    design = designs(full)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    choices = [sorted({ids[0] for form in (letter, " " + letter)
                       if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1}) for letter in CLASSES]
    assert all(choices)
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": DESCRIPTION + "\n" + clean(text)}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False
    ) + "Ответ:" for text in full.text.fillna("")]
    ids = tokenizer(prompts, add_special_tokens=False, verbose=False).input_ids
    ids = [sequence if len(sequence) <= 224 else sequence[:134] + sequence[-90:] for sequence in ids]
    partitions = StratifiedKFold(5, shuffle=True, random_state=537109).split(train, y)
    model_name = source.resolve().name.lower()
    true, false, results, heldout = [], [], [], []
    for fold, (a, b) in enumerate(partitions):
        if fold >= folds:
            break
        print("fold", fold + 1, flush=True)
        run, raw = fit_fold(source, (tokenizer, ids, choices), a, b, y, epochs, 537109 + fold,
                            batch_size, checkpointing)
        prev = stable_pred(design, y, a, b)
        prev /= prev.sum(1, keepdims=True)
        both = .8 * prev + .2 * softmax(raw, axis=1)
        old_hits = prev.argmax(1) == y[b]
        new_hits = both.argmax(1) == y[b]
        fixed = int(np.count_nonzero(new_hits & ~old_hits))
        lost = int(np.count_nonzero(old_hits & ~new_hits))
        true.append(fixed)
        false.append(lost)
        heldout.append(pd.DataFrame({"id": train.id.iloc[b].to_numpy(), "topic": y[b],
                                     "accepted": prev.argmax(1), "combined": both.argmax(1)}))
        pd.concat(heldout).to_csv(HERE / f"review_local_{model_name}_cv.csv", index=False)
        if fixed > lost and len(results) == fold:
            results.append(softmax(run(np.arange(len(train), len(full))), axis=1))
        del run
        torch.cuda.empty_cache()
        print("fixed", fixed, "lost", lost, "accepted accuracy", round(old_hits.mean(), 6), flush=True)
    pvalue = binomtest(sum(true), sum(true) + sum(false), .5, alternative="greater").pvalue if sum(true) + sum(false) else 1.
    print("paired totals", sum(true), sum(false), "p", round(pvalue, 6), flush=True)
    if folds >= 2 and len(results) == folds and sum(true) - sum(false) >= 8 * folds and pvalue < .125:
        np.testing.assert_array_equal(sample.id, test.id)
        baseline = stable_pred(design, y, np.arange(len(train)), np.arange(len(train), len(full)))
        baseline /= baseline.sum(1, keepdims=True)
        prob = .8 * baseline + .2 * np.mean(results, axis=0)
        sample.assign(topic=prob.argmax(1)).to_csv(HERE / f"task_10_review_local_{model_name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("--folds", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--epochs", type=int, choices=range(1, 4), default=2)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--checkpointing", action="store_true")
    parsed = parser.parse_args()
    main(parsed.model_directory, parsed.folds, parsed.epochs, parsed.batch_size, parsed.checkpointing)
