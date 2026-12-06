"""Train a Russian sentence-attention reader and compare it with the accepted review ensemble."""
import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn
from transformers import AutoModel, AutoTokenizer

from review_evaluate import HERE, inputs, designs, stable_pred

ENCODER = HERE.parent / "work/B/8/encoder"


class SentenceReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[0].requires_grad_(False)
        self.encoder.pooler.requires_grad_(False)
        size = self.encoder.config.hidden_size
        self.topic = nn.Sequential(nn.LayerNorm(size), nn.Dropout(.18), nn.Linear(size, 6))
        self.attention = nn.Linear(size + 2, 6)
        self.summary = nn.Sequential(nn.LayerNorm(size * 2 + 1), nn.Dropout(.18), nn.Linear(size * 2 + 1, 6))

    def forward(self, encoded, present, locations, ratings):
        state = self.encoder(**encoded).last_hidden_state
        mask = encoded.attention_mask[:, :, None]
        embedded = (state * mask).sum(1) / mask.sum(1)
        batch, positions = present.shape
        placed = embedded.new_zeros((batch, positions, embedded.shape[-1]))
        placed[present] = embedded
        concentration = self.attention(torch.cat([placed, locations], dim=2))
        concentration = concentration.masked_fill(~present[:, :, None], torch.finfo(concentration.dtype).min)
        attention = concentration.softmax(dim=1)
        topics = (attention * self.topic(placed)).sum(1)
        last = placed[torch.arange(batch), present.sum(1) - 1]
        return topics + .5 * self.summary(torch.cat([placed[:, 0], last, ratings[:, None]], dim=1))


def tokenize(frame, tokenizer):
    clean = frame.text.fillna("").map(lambda text: re.sub(r"\\n|\s+", " ", text)).tolist()
    parts = []
    review_sizes = []
    for text in clean:
        sentences = [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if len(s) >= 8] or [text]
        if len(sentences) > 5:
            sentences = [sentences[i] for i in np.linspace(0, len(sentences) - 1, 5, dtype=int)]
        parts.extend(sentences)
        review_sizes.append(len(sentences))
    parts = tokenizer(parts, add_special_tokens=False, verbose=False).input_ids
    all_sentences = [[tokenizer.cls_token_id, *(p if len(p) <= 68 else p[:35] + p[-33:]), tokenizer.sep_token_id]
                     for p in parts]
    groups = np.r_[0, np.cumsum(review_sizes)]
    return [all_sentences[a:b] for a, b in zip(groups[:-1], groups[1:])]


def run(scheme):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.manual_seed(537109)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(537109)
    train, test, _ = inputs(10)
    frame = pd.concat([train, test], ignore_index=True)
    y = train.topic.to_numpy()
    fold = (StratifiedKFold(5, shuffle=True, random_state=537109).split(train, y)
            if scheme == "random" else StratifiedGroupKFold(5, shuffle=True, random_state=93).split(train, y, train.rubrics.fillna("")))
    fitting, validation = next(fold)
    baseline = stable_pred(designs(frame), y, fitting, validation)
    baseline /= baseline.sum(axis=1, keepdims=True)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    pieces = tokenize(train, tokenizer)
    labels = torch.tensor(y, dtype=torch.long)
    ratings = torch.tensor((train.rating.to_numpy() - 3.) / 2., dtype=torch.float32)
    model = SentenceReader()
    params = [{"params": model.encoder.parameters(), "lr": 5e-5},
              {"params": [*model.topic.parameters(), *model.attention.parameters(), *model.summary.parameters()], "lr": .0007}]
    optimizer = torch.optim.AdamW(params, weight_decay=.025)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.04)

    def batches(indexes, shuffle=False):
        indexes = sorted(indexes, key=lambda i: sum(map(len, pieces[i])))
        batches_ = [indexes[i:i + 16] for i in range(0, len(indexes), 16)]
        if shuffle:
            rng.shuffle(batches_)
        return batches_

    def batch(indexes):
        counts = torch.tensor([len(pieces[i]) for i in indexes])
        tokens = [s for i in indexes for s in pieces[i]]
        encoded = tokenizer.pad({"input_ids": tokens}, return_tensors="pt")
        j = torch.arange(int(counts.max()))[None, :]
        present = j < counts[:, None]
        relative = j / (counts[:, None] - 1).clamp(min=1)
        positions = torch.stack([relative, (j == counts[:, None] - 1).float()], dim=2)
        return encoded, present, positions, ratings[indexes]

    observed = y[validation]
    results = []
    for epoch in range(1, 5):
        model.train()
        for j, indexes in enumerate(batches(fitting, shuffle=True)):
            score = model(*batch(indexes))
            loss = loss_fn(score, labels[indexes])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if j == 0 or j % 70 == 0:
                print("epoch", epoch, "batch", j, "loss", float(loss.detach()), flush=True)
        out = np.zeros((len(y), 6))
        model.eval()
        with torch.no_grad():
            for ids in batches(validation):
                out[ids] = model(*batch(ids)).numpy()
        p = softmax(out[validation], axis=1)
        for weight in (0., .15, .30, .50, 1.):
            score = (1 - weight) * baseline + weight * p
            results.append(dict(epoch=epoch, weight=weight, n=len(observed),
                                accuracy=accuracy_score(observed, score.argmax(axis=1)),
                                log_loss=log_loss(observed, score)))
        result = pd.DataFrame(results)
        result.to_csv(HERE / f"review_tiny_{scheme}_cv.csv", index=False)
        print(result.query("epoch == @epoch").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scheme", choices=("random", "rubrics"))
    run(parser.parse_args().scheme)
