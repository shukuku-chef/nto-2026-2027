"""Screen a discriminative review encoder on two fixed held-out folds."""
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from review14_lora import clean
from review_embeddings import ENCODER
from review_evaluate import HERE, designs, inputs, stable_pred


class EncoderReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True, dtype=torch.float32)
        self.encoder.embeddings.requires_grad_(False)
        self.classifier = nn.Sequential(nn.Dropout(.12), nn.Linear(2 * self.encoder.config.hidden_size, 6))

    def forward(self, inputs):
        hidden = self.encoder(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(2).to(hidden.dtype)
        mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(torch.cat((hidden[:, 0], mean), dim=1)).float()


def fit(tokenizer, tokens, truth, a, b, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EncoderReader().cuda()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 3e-5},
        {"params": model.classifier.parameters(), "lr": .0007},
    ], weight_decay=.025)
    ordered = np.asarray(sorted(a, key=lambda i: len(tokens[i])))
    batches = [ordered[i:i + 16] for i in range(0, len(ordered), 16)]
    steps = 3 * len(batches)
    warmup = max(1, steps // 12)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1., (step + 1) / warmup) * (1. - .83 * step / steps)
    )

    def scores(indices):
        batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt").to("cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(batch)

    @torch.inference_mode()
    def evaluate(indices):
        model.eval()
        order = np.argsort([len(tokens[i]) for i in indices])
        output = np.empty((len(indices), 6), dtype=np.float32)
        for i in range(0, len(order), 32):
            chunk = order[i:i + 32]
            output[chunk] = scores(indices[chunk]).cpu().numpy()
        return output

    started = time.monotonic()
    for epoch in range(3):
        model.train()
        for j in rng.permutation(len(batches)):
            ix = batches[j]
            y = torch.as_tensor(truth[ix], device="cuda")
            loss = F.cross_entropy(scores(ix), y, label_smoothing=.035)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
        forecast = evaluate(b)
        print("epoch", epoch + 1, "accuracy", (forecast.argmax(1) == truth[b]).mean(),
              "seconds", round(time.monotonic() - started, 1), flush=True)
    return evaluate, forecast


def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    train, test, sample = inputs(10)
    frame = pd.concat([train, test], ignore_index=True)
    design = designs(frame)
    truth = train.topic.to_numpy()
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    text = ("passage: " + frame.text.fillna("").map(clean)).tolist()
    sequences = tokenizer(text, truncation=True, max_length=176).input_ids
    partitions = StratifiedKFold(5, shuffle=True, random_state=537109).split(train, truth)
    results, test_probs, predictions = [], [], []
    for i, (a, b) in zip(range(2), partitions):
        print("fold", i + 1, flush=True)
        evaluate, raw = fit(tokenizer, sequences, truth, a, b, 537109 + i)
        old = stable_pred(design, truth, a, b)
        old /= old.sum(1, keepdims=True)
        proposal = (.80 * old + .20 * softmax(raw, axis=1)).argmax(1)
        before, after = old.argmax(1) == truth[b], proposal == truth[b]
        fixed, lost = int((after & ~before).sum()), int((before & ~after).sum())
        results.append((fixed, lost))
        predictions.append(pd.DataFrame({"id": train.id.iloc[b], "topic": truth[b],
                                         "accepted": old.argmax(1), "combined": proposal}))
        pd.concat(predictions).to_csv(HERE / "review_encoder_fit_cv.csv", index=False)
        print("baseline", before.sum(), "combined", after.sum(), "fixed", fixed, "lost", lost, flush=True)
        if fixed - lost < 4:
            print("No material held-out improvement", flush=True)
            return
        test_probs.append(softmax(evaluate(np.arange(len(train), len(frame))), axis=1))
        del evaluate
        torch.cuda.empty_cache()
    fixed, lost = np.sum(results, axis=0).astype(int)
    p = binomtest(fixed, fixed + lost, .5, alternative="greater").pvalue
    print("paired totals", int(fixed), int(lost), "p", round(p, 6), flush=True)
    if fixed - lost >= 16 and p < .125:
        a = np.arange(len(train))
        b = np.arange(len(train), len(frame))
        old = stable_pred(design, truth, a, b)
        old /= old.sum(1, keepdims=True)
        proposal = (.80 * old + .20 * np.mean(test_probs, axis=0)).argmax(1)
        np.testing.assert_array_equal(sample.id, test.id)
        sample.assign(topic=proposal).to_csv(HERE / "task_10_review_encoder.csv", index=False)


if __name__ == "__main__":
    main()
