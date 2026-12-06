"""Use nearby labeled examples to resolve uncertain review topics."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ad_completion import score_batch
from review14_lora import clean
from review_evaluate import HERE, designs, inputs, stable_pred
from review_pair_local import TOPICS, choose, contenders


def near_examples(vectors, truth, fitting, query, pair):
    similarity = vectors[query] @ vectors[fitting].T
    labels = truth[fitting]
    matching = pair[:, :, None] == labels[None, None, :]
    assert matching.any(axis=2).all()
    return fitting[np.where(matching, similarity[:, None, :], -np.inf).argmax(axis=2)]


def limit(text, size):
    if len(text) <= size:
        return text
    head = 2 * size // 3
    return text[:head] + " … " + text[-(size - head):]


def prompt(text, pair, examples, swapped):
    if swapped:
        pair = pair[::-1]
    assignments = ("B", "A") if swapped else ("A", "B")
    snippets = "\n".join(f"{limit(example, 215)} → {label}" for example, label in zip(examples, assignments, strict=True))
    return ("Какая тема главная в отзыве? Смотри, за что человек прежде всего хвалит или критикует заведение.\n"
            f"A — {TOPICS[pair[0]]}. B — {TOPICS[pair[1]]}.\n"
            f"Примеры с правильными ответами:\n{snippets}\n"
            f"Новый отзыв:\n{limit(text, 820)}\nОтветь одной буквой, A или B.")


@torch.inference_mode()
def read(model, tokenizer, variants, stories):
    formatted = [tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                 for text in stories]
    encoded = tokenizer(formatted, add_special_tokens=False, verbose=False).input_ids
    encoded = [items if len(items) <= 460 else items[:185] + items[-275:] for items in encoded]
    label = np.array([group for group, _ in variants])
    order = np.argsort([len(items) for items in encoded])
    odds = np.empty((len(encoded), 2), dtype=np.float32)
    start = time.monotonic()
    for i in range(0, len(order), 4):
        batch = order[i:i + 4]
        raw = score_batch(model, tokenizer, [encoded[j] for j in batch], variants).cpu().numpy()
        odds[batch] = np.column_stack([logsumexp(raw[:, label == group], axis=1) for group in range(2)])
        if i % 120 == 0:
            print(i + len(batch), "/", len(order), "seconds", round(time.monotonic() - start, 1), flush=True)
    assert np.isfinite(odds).all()
    return odds


def main(source):
    assert torch.cuda.is_available()
    model_name = source.resolve().name.lower()
    train, test, sample = inputs(10)
    frame = pd.concat([train, test], ignore_index=True)
    design = designs(frame)
    text = frame.text.fillna("").map(clean).to_numpy()
    target = train.topic.to_numpy()
    saved = np.load(HERE / "review_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(saved["ids"], frame.id)
    vectors = np.column_stack([saved["whole"], .65 * saved["mean"]])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-8)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    variants = [(group, path) for group, forms in enumerate((("A", " A", "**A**", "А"), ("B", " B", "**B**", "Б")))
                for path in sorted({tuple(tokenizer.encode(form, add_special_tokens=False)) for form in forms})]
    assert all(path for _, path in variants) and len({path for _, path in variants}) == len(variants)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={"": 0}, attn_implementation="sdpa").eval()

    def forecast(a, b):
        pair, gap, p = contenders(stable_pred(design, target, a, b))
        use = gap <= .35
        confident = pair[:, 0].copy()
        examples = near_examples(vectors, target, a, b[use], pair[use])
        items = [(text[row], possible, text[examples[j]])
                 for j, (row, possible) in enumerate(zip(b[use], pair[use], strict=True))]
        forward = [prompt(*item, False) for item in items]
        reverse = [prompt(*item, True) for item in items]
        hits = read(model, tokenizer, variants, forward + reverse)
        direct, swapped = np.split(hits, 2)
        # Bound each orientation's evidence before comparing the two directions.
        direct = np.column_stack([(direct[:, 0] - direct[:, 1]).clip(-4, 4), np.zeros(len(direct))])
        swapped = np.column_stack([(swapped[:, 0] - swapped[:, 1]).clip(-4, 4), np.zeros(len(swapped))])
        confident[use] = choose(pair[use], gap[use], p[use], direct, swapped)
        return pair[:, 0], confident

    scores, heldout = [], []
    scheme = StratifiedKFold(5, shuffle=True, random_state=537109).split(train, target)
    for i, (a, b) in zip(range(2), scheme):
        print("fold", i + 1, flush=True)
        old, new = forecast(a, b)
        correct, current = old == target[b], new == target[b]
        fixed, lost = int((current & ~correct).sum()), int((correct & ~current).sum())
        scores.append((fixed, lost))
        heldout.append(pd.DataFrame({"id": train.id.iloc[b].to_numpy(), "topic": target[b],
                                     "accepted": old, "combined": new}))
        print("baseline", correct.sum(), "combined", current.sum(), "fixed", fixed, "lost", lost, flush=True)
    pd.concat(heldout).to_csv(HERE / f"review_example_prompt_{model_name}_cv.csv", index=False)
    fixed, lost = np.sum(scores, axis=0).astype(int)
    p = binomtest(fixed, fixed + lost, .5, alternative="greater").pvalue if fixed + lost else 1.
    print("paired totals", int(fixed), int(lost), "p", round(p, 6), flush=True)
    if all(a > b for a, b in scores) and fixed - lost >= 16 and p < .125:
        _, labels = forecast(np.arange(len(train)), np.arange(len(train), len(frame)))
        np.testing.assert_array_equal(sample.id, test.id)
        sample.assign(topic=labels).to_csv(HERE / f"task_10_review_example_{model_name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    main(parser.parse_args().model_directory)
