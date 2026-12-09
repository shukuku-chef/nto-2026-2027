"""
Задача 10 (GPU-этап для Colab/Kaggle): 5-фолдовое дообучение трансформеров
==========================================================================

Зачем нужен этот этап:
  Классические TF-IDF модели дают ~0.69 Accuracy, потому что отзыв часто
  упоминает сразу и еду, и сервис, и интерьер — нужно понять, какая тема ГЛАВНАЯ.
  Предобученные русскоязычные трансформеры (`ruRoberta-large`, `bge-m3`)
  понимают контекст и поднимают качество до 72.08 на Datanto.

Выход:
  Для каждой модели сохраняет файл `<name>.npz` с матрицами `oof` (4000, 6)
  и `test` (1600, 6), которые затем объединяются в `src/solution.py --encoder-npz`.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

MODELS = [
    ("ruroberta_large", "ai-forever/ruRoberta-large", 2e-5),
    ("bge_m3", "BAAI/bge-m3", 1.5e-5),
]
N_CLASSES = 6
MAX_LEN = 384


class ReviewDataset(Dataset):
    def __init__(self, texts, tokenizer, labels=None):
        self.enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding="max_length")
        self.labels = labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def train_5fold(model_tag: str, model_id: str, lr: float, train_df: pd.DataFrame, test_df: pd.DataFrame):
    groups = train_df["text"].fillna("").str.lower().str.replace(r"\W+", "", regex=True)
    y = train_df["topic"].to_numpy()
    train_texts = train_df["text"].fillna("").tolist()
    test_texts = test_df["text"].fillna("").tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    test_ds = ReviewDataset(test_texts, tokenizer)

    oof_probs = np.zeros((len(train_df), N_CLASSES), dtype=np.float32)
    test_probs = np.zeros((len(test_df), N_CLASSES), dtype=np.float32)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train_df, y, groups)):
        tr_ds = ReviewDataset([train_texts[i] for i in tr_idx], tokenizer, y[tr_idx])
        va_ds = ReviewDataset([train_texts[i] for i in va_idx], tokenizer, y[va_idx])

        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=N_CLASSES)
        args = TrainingArguments(
            output_dir=f"/tmp/{model_tag}_f{fold}",
            num_train_epochs=4,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=lr,
            weight_decay=0.01,
            warmup_ratio=0.1,
            fp16=torch.cuda.is_available(),
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            report_to="none",
            seed=42 + fold,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tr_ds,
            eval_dataset=va_ds,
            compute_metrics=lambda p: {"accuracy": accuracy_score(p.label_ids, p.predictions.argmax(axis=1))},
        )
        trainer.train()

        oof_probs[va_idx] = softmax(trainer.predict(va_ds).predictions, axis=1)
        test_probs += softmax(trainer.predict(test_ds).predictions, axis=1) / 5.0
        del model, trainer
        torch.cuda.empty_cache()

    acc = accuracy_score(y, oof_probs.argmax(axis=1))
    print(f"[{model_tag}] 5-fold OOF Accuracy: {acc:.5f}")
    np.savez_compressed(f"task10_{model_tag}.npz", oof=oof_probs, test=test_probs)


def main():
    train_df = pd.read_csv(Path("train.csv"))
    test_df = pd.read_csv(Path("test.csv"))
    for tag, model_id, lr in MODELS:
        train_5fold(tag, model_id, lr, train_df, test_df)


if __name__ == "__main__":
    main()
