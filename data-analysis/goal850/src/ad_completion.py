"""Check whether scoring complete Russian answers fixes the decoder pilot."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from ad_cpu_reader import HERE, ROOT, YES_NO_PROMPT, WEIGHTS_SHA256, clean


def answers(tokenizer):
    words = [("Да", " Да", "**Да**"), ("Нет", " Нет", "**Нет**")]
    encoded = [sorted({tuple(tokenizer.encode(form, add_special_tokens=False)) for form in group}) for group in words]
    assert all(group for group in encoded) and not set(encoded[0]).intersection(encoded[1])
    return [(label, tokens) for label, group in enumerate(encoded) for tokens in group]


def score_batch(model, tokenizer, contexts, variants):
    device = model.device
    inputs = tokenizer.pad({"input_ids": contexts}, return_tensors="pt").to(device)
    first = model(**inputs, use_cache=True, logits_to_keep=1)
    first_tokens = torch.tensor([tokens[0] for _, tokens in variants], device=device)
    scores = first.logits[:, -1].float().log_softmax(dim=-1)[:, first_tokens]

    width = max(len(tokens) - 1 for _, tokens in variants)
    if not width:
        return scores

    continuations = torch.full((len(variants), width), tokenizer.pad_token_id, dtype=torch.long)
    continuation_mask = torch.zeros_like(continuations)
    for column, (_, tokens) in enumerate(variants):
        length = len(tokens) - 1
        continuations[column, :length] = torch.tensor(tokens[:-1], dtype=torch.long)
        continuation_mask[column, :length] = 1

    cache = first.past_key_values
    cache.batch_repeat_interleave(len(variants))
    attention = torch.cat((inputs.attention_mask.repeat_interleave(len(variants), dim=0),
                           continuation_mask.repeat(len(contexts), 1).to(device)), dim=1)
    continuation_logits = model(input_ids=continuations.repeat(len(contexts), 1).to(device),
                                attention_mask=attention, past_key_values=cache,
                                use_cache=True).logits.float().log_softmax(dim=-1)
    for column, (_, tokens) in enumerate(variants):
        if len(tokens) > 1:
            path = continuation_logits[column::len(variants), :len(tokens) - 1]
            target = torch.tensor(tokens[1:], device=device).view(1, -1, 1).expand(len(contexts), -1, -1)
            scores[:, column] += path.gather(2, target).sum(dim=1).ravel()
    return scores


@torch.inference_mode()
def likelihood(model, tokenizer, texts):
    prefixes = [tokenizer.apply_chat_template(
        [{"role": "user", "content": YES_NO_PROMPT + "\n" + clean(text)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    ) for text in texts]
    contexts = tokenizer(prefixes, add_special_tokens=False, verbose=False).input_ids
    contexts = [s if len(s) <= 228 else s[:150] + s[-78:] for s in contexts]
    variants = answers(tokenizer)
    labels = np.array([label for label, _ in variants])
    result = np.empty((len(contexts), len(variants)), dtype=np.float32)
    ordered = sorted(range(len(contexts)), key=lambda j: len(contexts[j]))
    start = time.monotonic()
    for i in range(0, len(contexts), 4):
        batch = ordered[i:i + 4]
        result[batch] = score_batch(model, tokenizer, [contexts[j] for j in batch], variants).cpu().numpy()
        if i % 24 == 0:
            print(len(batch) + i, "/", len(contexts), "seconds", round(time.monotonic() - start, 1), flush=True)
    return logsumexp(result[:, labels == 0], axis=1) - logsumexp(result[:, labels == 1], axis=1)


def main(source):
    from hashlib import file_digest

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    with (source / "model.safetensors").open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == WEIGHTS_SHA256
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    raw = pd.read_csv(ROOT / "data/9/train.csv").set_index("id")
    prior = pd.read_csv(HERE / "ad_cpu_validation.csv").set_index("id")
    blind = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id")
    rng = np.random.default_rng(744703)
    chosen = np.unique(np.r_[blind.index.to_numpy(), rng.choice(prior.index, size=48, replace=False)])
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16).eval()
    small_check = [
        "Купите новый телефон у нас. По промокоду СЕЗОН скидка 20% до конца недели. Оформите заказ на сайте.",
        "В пятницу после дождя закрыли старый мост. Движение восстановят после осмотра конструкции.",
    ]
    smoke = likelihood(model, tokenizer, small_check)
    print("full answer likelihood on controlled examples", smoke.tolist(), flush=True)
    if smoke[0] <= smoke[1]:
        print("The controlled comparison failed.", flush=True)
        return
    p = pd.Series(likelihood(model, tokenizer, raw.loc[chosen, "text"].fillna("")), index=chosen, name="raw")
    p.to_csv(HERE / "ad_completion_validation.csv")
    actual = raw.loc[p.index, "is_ad"]
    print("observed AUC", roc_auc_score(actual, p), flush=True)
    print("blind manual AUC", roc_auc_score(blind.reader, p.loc[blind.index]), flush=True)


def gpu_check(source, complete_train=False, test_only=False):
    from ad14_evaluate import evaluate, preset

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={"": 0}, attn_implementation="sdpa").eval()
    train, test = [pd.read_csv(ROOT / "data/9" / f"{name}.csv") for name in ("train", "test")]
    name = source.resolve().name.lower()
    audit = HERE / f"ad_completion_{name}_validation.npz"
    if test_only:
        prediction = likelihood(model, tokenizer, test.text.fillna(""))
        assert np.isfinite(prediction).all() and len(test) == 2209
        destination = HERE / f"ad_completion_{name}_test.npz"
        np.savez_compressed(destination, ids=test.id, raw=prediction)
        print("Saved test scores", destination, flush=True)
        return
    if complete_train:
        existing = np.load(audit, allow_pickle=False)
        first = pd.Series(existing["raw"], index=existing["ids"])
        assert first.index.is_unique and np.isfinite(first).all()
        extra = train.loc[~train.id.isin(first.index)]
        raw = likelihood(model, tokenizer, extra.text.fillna(""))
        predictions = pd.concat([first, pd.Series(raw, index=extra.id)]).loc[train.id]
        assert predictions.index.is_unique and np.isfinite(predictions).all()
        destination = HERE / f"ad_completion_{name}_train.npz"
        np.savez_compressed(destination, ids=train.id, raw=predictions.to_numpy())
        print("Saved training scores", destination, flush=True)
        return
    indexes = preset()
    valid = train.loc[train.id.isin(indexes)]
    assert len(valid) == len(indexes) and len(test) == 2209
    validation = likelihood(model, tokenizer, valid.text.fillna(""))
    assert np.isfinite(validation).all()
    manual = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id")
    by_id = pd.Series(validation, index=valid.id)
    print("observed AUC", roc_auc_score(valid.is_ad, validation), flush=True)
    print("blind manual AUC", roc_auc_score(manual.reader, by_id.loc[manual.index]), flush=True)
    report = HERE / f"ad_completion_{name}_cv.csv"
    np.savez_compressed(audit, ids=valid.id, raw=validation)
    if evaluate(audit, report) is None:
        print("Validation threshold not met", flush=True)
        return
    prediction = likelihood(model, tokenizer, test.text.fillna(""))
    assert np.isfinite(prediction).all()
    full = HERE / f"ad_completion_{name}_all.npz"
    np.savez_compressed(full, valid_ids=valid.id, valid=validation, test_ids=test.id, test=prediction)
    assert evaluate(full, report) is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu-full", action="store_true")
    mode.add_argument("--gpu-train-scores", action="store_true")
    mode.add_argument("--gpu-test-scores", action="store_true")
    args = parser.parse_args()
    if args.gpu_full or args.gpu_train_scores or args.gpu_test_scores:
        gpu_check(args.model_directory, complete_train=args.gpu_train_scores, test_only=args.gpu_test_scores)
    else:
        main(args.model_directory)
