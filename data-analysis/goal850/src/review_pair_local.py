"""Learn to resolve a genuinely uncertain pair of review topics from the text."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
import torch

from review14_lora import clean
from review_evaluate import HERE, designs, inputs, stable_pred
from review_local import fit_fold


TOPICS = ("еда и напитки", "обслуживание и персонал", "цены", "атмосфера и место",
          "время и ожидание", "без конкретики или другое")


def contenders(p):
    order = np.argsort(-p, axis=1, kind="stable")[:, :2]
    choices = np.take_along_axis(p, order, axis=1)
    return order, choices[:, 0] - choices[:, 1], choices[:, 0] / choices.sum(1)


def choose(pair, gap, probability, read_forward, read_reverse):
    relative = ((read_forward[:, 0] - read_forward[:, 1])
                + (read_reverse[:, 1] - read_reverse[:, 0])) / 2
    calibrated = expit(.55 * logit(probability.clip(.001, .999)) + .45 * relative)
    return pair[np.arange(len(pair)), ((gap <= .35) & (calibrated < .5)).astype(int)]


def encode(tokenizer, raw, pairs):
    templates = [tokenizer.apply_chat_template([{"role": "user", "content": (
        "Определи, какая из двух тем является главной в отзыве. Учитывай основную причину похвалы "
        "или жалобы. Ответь одной буквой A или B.\n"
        f"A: {TOPICS[a]}. B: {TOPICS[b]}.\nОтзыв:\n{text}")}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) + "Ответ:"
        for text, (a, b) in zip(raw, pairs, strict=True)]
    ids = tokenizer(templates, add_special_tokens=False, verbose=False).input_ids
    return [sequence if len(sequence) <= 224 else sequence[:134] + sequence[-90:] for sequence in ids]


def heldout_probabilities(design, y, a, seed):
    oof = np.empty((len(a), 6))
    for p, q in StratifiedKFold(4, shuffle=True, random_state=seed).split(a, y[a]):
        oof[q] = stable_pred(design, y, a[p], a[q])
    return oof


def main(source, epochs, batch_size, checkpointing, symmetric):
    from transformers import AutoTokenizer

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(torch.cuda.get_device_name(), flush=True)
    train, test, sample = inputs(10)
    frame = pd.concat([train, test], ignore_index=True)
    raw = frame.text.fillna("").map(clean).to_numpy()
    y = train.topic.to_numpy()
    design = designs(frame)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    choices = [sorted({ids[0] for form in (letter, " " + letter)
                       if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1}) for letter in "AB"]
    assert all(choices)
    ids_test = np.arange(len(train), len(frame))
    base_test = contenders(stable_pred(design, y, np.arange(len(train)), ids_test))
    test_pair = base_test[0]
    heldout_rows = []
    alternatives = []
    changes = []
    splits = StratifiedKFold(5, shuffle=True, random_state=537109).split(train, y)
    model_name = source.resolve().name.lower() + ("-symmetric" if symmetric else "")
    for i, (a, b) in zip(range(2), splits):
        seed = 537109 + i
        rng = np.random.default_rng(seed)
        fitting_pairs, difficulty, _ = contenders(heldout_probabilities(design, y, a, seed))
        keep = (difficulty <= .475) & (fitting_pairs == y[a, None]).any(1)
        training_pairs = fitting_pairs[keep].copy()
        reverse = rng.random(len(training_pairs)) < .5
        training_pairs[reverse] = training_pairs[reverse, ::-1]
        validation_pair, validation_gap, validation_p = contenders(stable_pred(design, y, a, b))
        display = np.concatenate([raw[a[keep]], raw[b], raw[b], raw[ids_test], raw[ids_test]])
        pairs = np.vstack([training_pairs, validation_pair, validation_pair[:, ::-1], test_pair, test_pair[:, ::-1]])
        reverse_examples = None
        if symmetric:
            reverse_examples = np.arange(len(display), len(display) + len(training_pairs))
            display = np.concatenate([display, raw[a[keep]]])
            pairs = np.vstack([pairs, training_pairs[:, ::-1]])
        encoded = encode(tokenizer, display, pairs)
        n, m = len(training_pairs), len(b)
        f, v, w = np.arange(n), np.arange(n, n + m), np.arange(n + m, n + 2 * m)
        truth = np.r_[(training_pairs[:, 1] == y[a[keep]]).astype(int),
                      np.where(validation_pair[:, 1] == y[b], 1, np.where(validation_pair[:, 0] == y[b], 0, -1))]
        print("pair fold", i + 1, "training rows", n, flush=True)
        run, first = fit_fold(source, (tokenizer, encoded, choices), f, v, truth,
                              epochs, seed, batch_size, checkpointing, reverse_examples)
        changed = choose(validation_pair, validation_gap, validation_p, first, run(w))
        correct = validation_pair[:, 0] == y[b]
        new = changed == y[b]
        fixed = int((new & ~correct).sum())
        lost = int((correct & ~new).sum())
        changes.append((fixed, lost))
        heldout_rows.append(pd.DataFrame({"id": train.id.iloc[b].to_numpy(), "topic": y[b],
                                          "accepted": validation_pair[:, 0], "combined": changed}))
        pd.concat(heldout_rows).to_csv(HERE / f"review_pair_local_{model_name}_cv.csv", index=False)
        print("baseline", correct.sum(), "combined", new.sum(), "fixed", fixed, "lost", lost, flush=True)
        if fixed > lost and len(alternatives) == i:
            start = n + 2 * m
            t = np.arange(start, start + len(test))
            forward, backward = run(t), run(t + len(test))
            alternatives.append(np.stack([forward, backward]))
        del run
        torch.cuda.empty_cache()
    fixed, lost = np.sum(changes, axis=0).astype(int)
    pvalue = binomtest(fixed, fixed + lost, .5, alternative="greater").pvalue if fixed + lost else 1.
    print("paired totals", int(fixed), int(lost), "p", round(pvalue, 6), flush=True)
    if len(alternatives) == 2 and fixed - lost >= 16 and pvalue < .125:
        forward, reverse = np.mean(alternatives, axis=0)
        chosen = choose(*base_test, forward, reverse)
        np.testing.assert_array_equal(sample.id, test.id)
        sample.assign(topic=chosen).to_csv(HERE / f"task_10_review_pair_{model_name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("--epochs", type=int, choices=range(1, 4), default=2)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--symmetric", action="store_true")
    parsed = parser.parse_args()
    main(parsed.model_directory, parsed.epochs, parsed.batch_size, parsed.checkpointing, parsed.symmetric)
