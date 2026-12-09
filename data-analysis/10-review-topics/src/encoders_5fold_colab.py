"""5-Fold fine-tuning of BAAI/bge-m3 and ai-forever/ruRoberta-large on Task 10 (Review Topics)."""
import gc
import glob
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

OUT = Path("/kaggle/working")
SEED = 537109


def find_file(name: str) -> Path:
    matches = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {name} in /kaggle/input")
    return Path(matches[0])


def clean(text: str) -> str:
    return re.sub(r"\\n|\s+", " ", str(text)).strip()


class ReviewDS(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate(pad_id):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attn = []
        for x in batch:
            l = len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * (max_len - l))
            attn.append(x["attention_mask"] + [0] * (max_len - l))
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out
    return collate


def run_backbone(model_name, short_name, tr, te, y, lr=1.5e-5, epochs=5, bs=16, max_len=320):
    t0 = time.time()
    print(f"\n================ {short_name} ({model_name}) ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_texts = tr["text"].fillna("").map(clean).tolist()
    te_texts = te["text"].fillna("").map(clean).tolist()
    tr_enc = tokenizer(tr_texts, truncation=True, max_length=max_len)
    te_enc = tokenizer(te_texts, truncation=True, max_length=max_len)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = make_collate(pad_id)
    te_loader = DataLoader(ReviewDS(te_enc), batch_size=32, shuffle=False, collate_fn=collate)

    oof = np.zeros((len(tr), 6), dtype=np.float32)
    test_folds = np.zeros((5, len(te), 6), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(tr, y)):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)
        tr_sub = {k: [v[i] for i in tr_idx] for k, v in tr_enc.items()}
        va_sub = {k: [v[i] for i in va_idx] for k, v in tr_enc.items()}
        tr_loader = DataLoader(ReviewDS(tr_sub, y[tr_idx]), batch_size=bs, shuffle=True, collate_fn=collate)
        va_loader = DataLoader(ReviewDS(va_sub, y[va_idx]), batch_size=32, shuffle=False, collate_fn=collate)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=6).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(tr_loader) * epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda")

        best_acc, best_ll, best_va, best_state = -1.0, 1e9, None, None
        for ep in range(1, epochs + 1):
            model.train()
            for batch in tr_loader:
                batch = {k: v.cuda() for k, v in batch.items()}
                labels = batch.pop("labels")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**batch).logits
                    loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            model.eval()
            va_preds = []
            with torch.inference_mode():
                for batch in va_loader:
                    batch = {k: v.cuda() for k, v in batch.items() if k != "labels"}
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        va_preds.append(model(**batch).logits.float().cpu().numpy())
            va_lg = np.concatenate(va_preds, axis=0)
            va_pr = torch.softmax(torch.from_numpy(va_lg), dim=1).numpy()
            acc = accuracy_score(y[va_idx], va_lg.argmax(1))
            ll = log_loss(y[va_idx], va_pr, labels=list(range(6)))
            if (acc > best_acc) or (acc == best_acc and ll < best_ll):
                best_acc, best_ll = acc, ll
                best_va = va_lg.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        te_preds = []
        with torch.inference_mode():
            for batch in te_loader:
                batch = {k: v.cuda() for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    te_preds.append(model(**batch).logits.float().cpu().numpy())
        oof[va_idx] = best_va
        test_folds[fold] = np.concatenate(te_preds, axis=0)
        print(f"{short_name} fold {fold}: acc={best_acc:.5f} ll={best_ll:.5f} ({time.time()-t0:.0f}s)", flush=True)

        del model, optimizer, scheduler, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()

    full_acc = accuracy_score(y, oof.argmax(1))
    full_ll = log_loss(y, torch.softmax(torch.from_numpy(oof), dim=1).numpy(), labels=list(range(6)))
    print(f">>> {short_name} 5-FOLD OOF: acc={full_acc:.5f} ll={full_ll:.5f}", flush=True)
    np.savez_compressed(
        OUT / f"task10_{short_name}.npz",
        train_ids=tr["id"].to_numpy(),
        test_ids=te["id"].to_numpy(),
        oof_logits=oof,
        test_logits_folds=test_folds,
    )
    return oof, test_folds.mean(axis=0)


def main():
    tr = pd.read_csv(find_file("task10_train.csv"))
    te = pd.read_csv(find_file("task10_test.csv"))
    y = tr["topic"].to_numpy(dtype=np.int64)
    oof1, te1 = run_backbone("BAAI/bge-m3", "bge_m3", tr, te, y, lr=1.5e-5, epochs=5, bs=16)
    oof2, te2 = run_backbone("ai-forever/ruRoberta-large", "ruroberta_large", tr, te, y, lr=1.5e-5, epochs=5, bs=16)
    blend_oof = 0.55 * oof1 + 0.45 * oof2
    blend_te = 0.55 * te1 + 0.45 * te2
    print(f"\n=== BLEND (bge_m3 + ruRoberta-large) OOF acc={accuracy_score(y, blend_oof.argmax(1)):.5f} ===", flush=True)
    pd.DataFrame({"id": te["id"], "topic": blend_te.argmax(1)}).to_csv(
        OUT / "task10_encoders_sub.csv", index=False
    )


if __name__ == "__main__":
    main()
