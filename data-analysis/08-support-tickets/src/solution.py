"""
Задача 08: Поддержка (Accuracy, результат Datanto: 99.28)
=========================================================

Главная идея (точная инверсия официальной нейросети приоритета):
  При переносе базы потерялся столбец `issue_code` (0..9), но сохранился
  приоритет `score` (округлённый до 3 знаков) и сама официальная нейросеть
  (`cointegrated/rubert-tiny2` + `data/model/head.pt`), которая его вычисляет!

Как работает алгоритм:
  1. Для каждого обращения подставляем по очереди все 10 возможных типов
     проблемы `issue_code ∈ {0, ..., 9}` и вычисляем `score_k` через официальную
     модель `data/model/score.py`.
  2. Находим всех кандидатов `k`, для которых `|score_k - score| <= 0.0005005`
     (половина шага округления до 3 знаков после запятой).
  3. В >99% случаев подходит ровно один `issue_code`. Если совпало 2+ кандидата
     (редкая коллизия округления), выбираем наиболее частый `issue_code` для
     данного продукта `product` по статистике из `train.csv` (байесовский априор).

Требования:
  torch, transformers (энкодер `cointegrated/rubert-tiny2` скачивается автоматически, ~120 МБ).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"
MODEL_DIR = DATA_DIR / "model"
ROUNDING_TOL = 0.0005005  # Допуск округления score до 3 знаков после запятой


def load_scoring_model(encoder_path: str = "cointegrated/rubert-tiny2"):
    """Загружает официальную модель приоритета (rubert-tiny2 + head.pt)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    sys.path.insert(0, str(MODEL_DIR))
    from score import build_head, render, score_texts

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(encoder_path)
    encoder = AutoModel.from_pretrained(encoder_path).eval()
    head = build_head().eval()
    head.load_state_dict(torch.load(MODEL_DIR / "head.pt", map_location="cpu"))
    return (tokenizer, encoder, head), render, score_texts


def compute_all_10_scores(df: pd.DataFrame, issue_names: list[str], model, render_fn, score_fn, batch_size: int = 32) -> np.ndarray:
    """
    Для каждой строки df прогоняет официальную модель со всеми 10 вариантами issue_code.
    Возвращает матрицу (N, 10) предсказанных значений score.
    """
    scores = np.empty((len(df), len(issue_names)), dtype=float)
    for start in range(0, len(df), batch_size):
        batch = df.iloc[start : start + batch_size]
        texts = [render_fn(row, issue) for row in batch.to_dict("records") for issue in issue_names]
        scores[start : start + len(batch)] = score_fn(model, texts).reshape(-1, len(issue_names))
    return scores


def decode_issue_codes(df: pd.DataFrame, all_scores: np.ndarray, train_prior_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Выбирает issue_code по совпадению с записанным score (с точностью 0.0005).
    Коллизии разрешает по частоте P(issue_code | product) из обучающей выборки.
    """
    errors = np.abs(all_scores - df["score"].to_numpy()[:, None])
    candidates = errors <= ROUNDING_TOL

    # Таблица условных частот P(issue_code | product) + сглаживание Лапласа (+1)
    counts = pd.crosstab(train_prior_df["product"], train_prior_df["issue_code"]).reindex(columns=range(10), fill_value=0)
    priors = counts.reindex(df["product"]).fillna(0).to_numpy() + 1.0

    best_among_candidates = np.argmax(np.where(candidates, priors, 0.0), axis=1)
    pred = np.where(candidates.any(axis=1), best_among_candidates, errors.argmin(axis=1))
    n_candidates = candidates.sum(axis=1)
    return pred, n_candidates


def main():
    parser = argparse.ArgumentParser(description="Задача 08: Поддержка (инверсия модели)")
    parser.add_argument("--encoder", default="cointegrated/rubert-tiny2", help="Путь или HF-имя энкодера")
    parser.add_argument("--val-size", type=int, default=500, help="Сколько строк train проверить на валидации")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    issue_names = pd.read_csv(DATA_DIR / "issues.csv").sort_values("issue_code")["issue"].tolist()

    model, render_fn, score_fn = load_scoring_model(args.encoder)

    # Быстрая проверка точности инверсии на случайной подвыборке train
    rng = np.random.default_rng(77)
    val_idx = np.sort(rng.choice(len(train), size=min(args.val_size, len(train)), replace=False))
    val_df = train.iloc[val_idx].reset_index(drop=True)
    prior_df = train.drop(index=val_idx)

    val_scores = compute_all_10_scores(val_df, issue_names, model, render_fn, score_fn)
    val_pred, val_ncand = decode_issue_codes(val_df, val_scores, prior_df)
    val_acc = float(np.mean(val_pred == val_df["issue_code"].to_numpy()))
    max_err = float(np.max(np.abs(val_scores[np.arange(len(val_df)), val_df["issue_code"]] - val_df["score"])))
    print(f"Валидация ({len(val_df)} строк): Accuracy={val_acc:.5f}, max|score_err|={max_err:.6f}, "
          f"уникальных={int((val_ncand == 1).sum())}, коллизий={int((val_ncand > 1).sum())}")

    # Прогноз на test.csv
    test_scores = compute_all_10_scores(test, issue_names, model, render_fn, score_fn)
    test_pred, test_ncand = decode_issue_codes(test, test_scores, train)
    print(f"Test ({len(test)} строк): уникальных={int((test_ncand == 1).sum())}, "
          f"коллизий={int((test_ncand > 1).sum())}, без совпадений={int((test_ncand == 0).sum())}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "issue_code": test_pred}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(test_pred)} строк)")


if __name__ == "__main__":
    main()
