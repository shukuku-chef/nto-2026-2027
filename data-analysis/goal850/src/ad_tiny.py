"""Fine-tune a CPU-sized Russian encoder on marked and independently read posts."""
import argparse
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
from transformers import AutoModel, AutoTokenizer

from ad_semantic import adjustments, representation


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / "work/C/second"
ENCODER = ROOT / "work/B/8/encoder"


class AdReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[0].requires_grad_(False)
        self.encoder.pooler.requires_grad_(False)
        size = self.encoder.config.hidden_size
        self.readout = nn.Sequential(nn.LayerNorm(2 * size), nn.Dropout(.15), nn.Linear(2 * size, 2))

    def forward(self, tokens):
        state = self.encoder(**tokens).last_hidden_state
        mask = tokens.attention_mask[:, :, None]
        average = (state * mask).sum(dim=1) / mask.sum(dim=1)
        base, residual = self.readout(torch.cat([state[:, 0], average], dim=1)).unbind(dim=1)
        return torch.stack([base, base + residual], dim=1)


def tokenize(posts, tokenizer):
    clean = posts.text.fillna("").map(lambda text: re.sub(r"\s+", " ", text)).tolist()
    encoded = tokenizer(clean, add_special_tokens=False, verbose=False).input_ids
    # Native promotion is often appended to an otherwise editorial first paragraph.
    return [[tokenizer.cls_token_id, *(ids if len(ids) <= 122 else ids[:62] + ids[-60:]), tokenizer.sep_token_id]
            for ids in encoded]


def manual_labels(train):
    former = pd.read_csv(HERE / "ad_blind_audit.csv", usecols=["id", "reader"]).rename(columns={"reader": "semantic"})
    audit = pd.read_csv(HERE / "ad_editorial_answers.tsv", sep="\t", header=None, names=["case", "judge"])
    new = pd.read_csv(HERE / "ad_editorial_plan.csv").merge(audit, on="case", validate="one_to_one")
    strong = new.source.eq("train") & new.judge.abs().eq(2)
    newer = new.loc[strong, ["id", "judge"]].assign(semantic=lambda v: (v.judge > 0).astype(float))
    independent = pd.concat([former, newer[["id", "semantic"]]], ignore_index=True)
    assert independent.id.is_unique
    return train.id.map(independent.set_index("id").semantic).to_numpy()


def batches(indexes, pieces, generator=None):
    groups = sorted(indexes, key=lambda i: len(pieces[i]))
    result = [groups[i:i + 24] for i in range(0, len(groups), 24)]
    if generator:
        generator.shuffle(result)
    return result


def fit(train, pieces, tokenizer, fitting, validation, epochs=3):
    labels = train.is_ad.to_numpy()
    independent = manual_labels(train)
    generator = np.random.default_rng(744703)
    torch.manual_seed(744703)
    model = AdReader()
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 5e-5},
                                   {"params": model.readout.parameters(), "lr": .0007}], weight_decay=.025)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    y = torch.as_tensor(labels, dtype=torch.float32)
    known = np.isfinite(independent)
    independent = torch.tensor(np.nan_to_num(independent), dtype=torch.float32)

    def encode(ids):
        return tokenizer.pad({"input_ids": [pieces[i] for i in ids]}, return_tensors="pt")

    @torch.no_grad()
    def predict():
        model.eval()
        out = np.zeros((len(pieces), 2))
        for ids in batches(validation, pieces):
            out[ids] = model(encode(ids)).numpy()
        return out[validation]

    for epoch in range(1, epochs + 1):
        model.train()
        for j, ids in enumerate(batches(fitting, pieces, generator)):
            p = model(encode(ids))
            original = y[ids]
            correct = torch.as_tensor(known[ids]) & original.eq(0)
            soft = torch.where(correct, independent[ids], .02 + .96 * original)
            semantic_weight = torch.where(correct, 5., torch.where(original.eq(1), 1.4, .45))
            fit_loss = loss_fn(p[:, 0], original).mean() + .6 * (semantic_weight * loss_fn(p[:, 1], soft)).mean()
            optimizer.zero_grad(set_to_none=True)
            fit_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if j == 0 or j % 70 == 0:
                print("epoch", epoch, "batch", j, "loss", float(fit_loss.detach()), flush=True)
        yield epoch, predict()


def ranks(array):
    return rankdata(array) / (len(array) + 1)


def run(scheme, masking):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    reference = pd.read_csv(BENCH / f"{scheme}_natural.csv").set_index("id")
    validation = np.flatnonzero(train.id.isin(reference.index))
    fitting = np.flatnonzero(~train.id.isin(reference.index))
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    pieces = tokenize(train, tokenizer)
    reference = reference.loc[train.id.iloc[validation]]
    result = []
    known = pd.read_csv(BENCH / f"{scheme}_{masking}.csv").set_index("id").loc[reference.index]
    learning = train.copy()
    if masking != "natural":
        sys.path.insert(0, str(BENCH))
        from experiment import scenario_masks

        _, hide = scenario_masks(train)[masking]
        learning.loc[hide, "is_ad"] = 0
    all_posts = pd.concat([train, test], ignore_index=True)
    vectors = np.load(HERE / "ad_embeddings.npz", allow_pickle=False)
    np.testing.assert_array_equal(vectors["ids"], all_posts.id)
    x = representation(vectors["vectors"], all_posts.channel)
    clf = LogisticRegression(C=20, max_iter=1600).fit(x[fitting], learning.is_ad.iloc[fitting])
    semantic = ranks(clf.decision_function(x[validation]))
    baseline = ranks(dict(adjustments(ranks(known.v3), semantic))["centre"])
    use = known.type_at_risk & (known.truth.eq(0) | known.masked_positive) if masking != "natural" else np.ones(len(known), bool)
    for epoch, scores in fit(learning, pieces, tokenizer, fitting, validation):
        for col, variant in enumerate(("marking", "semantic")):
            reader = logit(ranks(scores[:, col])).clip(-3, 3)
            for scale in (0., .20, .40, .65):
                blended = expit(logit(baseline) + (.2 + .8 * 4 * baseline * (1 - baseline)) * scale * reader)
                result.append(dict(epoch=epoch, scenario=masking, method=variant, scale=scale,
                                   auc=roc_auc_score(known.truth, blended),
                                   matched=roc_auc_score(known.truth[use], blended[use])))
        print(pd.DataFrame(result).query("epoch == @epoch").round(5).to_string(index=False), flush=True)
        pd.DataFrame(result).to_csv(HERE / f"ad_tiny_{scheme}_{masking}_cv.csv", index=False)
        np.savez_compressed(HERE / f"ad_tiny_{scheme}_{masking}.npz", ids=reference.index.to_numpy(), raw=scores, epoch=epoch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scheme", choices=("random", "future"))
    parser.add_argument("--mask", choices=("natural", "native", "direct"), default="natural")
    options = parser.parse_args()
    run(options.scheme, options.mask)
