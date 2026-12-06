"""Модель «Приоритет»: энкодер cointegrated/rubert-tiny2 + обученная голова (head.pt).

Модель читает карточку обращения — текст, который собирается из полей строки
строго по шаблону TEMPLATE, — и выдает приоритет от 0 до 1.

Из кода:

    import sys
    import pandas as pd
    sys.path.append("model")                          # score.py и head.pt лежат в папке model/ рядом с данными
    from score import load_model, score_rows
    model = load_model("model")                       # папка с head.pt
    issues = pd.read_csv("issues.csv")
    rows = pd.read_csv("train.csv")
    scores = score_rows(model, rows, issues)          # numpy-массив приоритетов

Из командной строки:

    python score.py model train.csv issues.csv out.csv

Тип проблемы берется из столбца `issue_code` строки (расшифровка — issues.csv) или из столбца
`issue` с названием. В test.csv `issue_code` пуст: чтобы оценить строку теста, подставьте проверяемый
код сами, иначе в карточке будет «Проблема: nan».

Энкодер скачивается с Hugging Face при первом запуске (около 120 МБ) и
кэшируется. Все считается на CPU; тысяча карточек — несколько секунд.
Нужны пакеты torch, transformers, pandas, numpy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ENCODER = "cointegrated/rubert-tiny2"
TEMPLATE = (
    "Клиент из города {city}, тариф {plan}, с нами {tenure_months} мес., ранее обращений: {prev_tickets}. "
    "Обращение через {channel}. Продукт: {product}. Проблема: {issue}."
)
FIELDS = ["city", "plan", "tenure_months", "prev_tickets", "channel", "product"]


def render(row, issue: str) -> str:
    """Карточка обращения: строка таблицы + название типа проблемы."""
    return TEMPLATE.format(**{f: row[f] for f in FIELDS}, issue=issue)


def build_head() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(312, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 1),
        torch.nn.Sigmoid(),
    )


def load_encoder():
    tok = AutoTokenizer.from_pretrained(ENCODER)
    enc = AutoModel.from_pretrained(ENCODER).eval()
    return tok, enc


def load_model(model_dir: str | Path):
    tok, enc = load_encoder()
    head = build_head()
    head.load_state_dict(torch.load(Path(model_dir) / "head.pt", map_location="cpu"))
    head.eval()
    return tok, enc, head


@torch.no_grad()
def embed(tok, enc, texts: list[str], batch_size: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), batch_size):
        x = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=96, return_tensors="pt")
        out.append(enc(**x).last_hidden_state[:, 0])
    return torch.cat(out)


@torch.no_grad()
def score_texts(model, texts: list[str]) -> np.ndarray:
    tok, enc, head = model
    return head(embed(tok, enc, texts)).squeeze(1).numpy()


def score_rows(model, rows: pd.DataFrame, issues: pd.DataFrame) -> np.ndarray:
    """Приоритет каждой строки. В rows должен быть issue_code (число) или issue (название)."""
    names = issues.set_index("issue_code")["issue"]
    issue_names = rows["issue"] if "issue" in rows.columns else rows["issue_code"].map(names)
    texts = [render(r, s) for (_, r), s in zip(rows.iterrows(), issue_names)]
    return score_texts(model, texts)


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    model_dir, rows_csv, issues_csv, out_csv = sys.argv[1:]
    model = load_model(model_dir)
    rows = pd.read_csv(rows_csv)
    issues = pd.read_csv(issues_csv)
    rows["score_model"] = score_rows(model, rows, issues).round(3)
    rows.to_csv(out_csv, index=False)
    print(f"{len(rows)} строк → {out_csv}")


if __name__ == "__main__":
    main()
