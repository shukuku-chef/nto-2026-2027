"""
Задача 02: Новая линия — сортировка яблок (ROC-AUC, результат Datanto: 65.95)
=============================================================================

Главная идея (борьба со сдвигом домена по температуре):
  В train яблоки сканировали в холодной лаборатории (~4°C), а в test — на новой
  сортировочной линии в тёплом цеху. При нагревании яблоки выделяют гораздо больше
  этилена (`ethylene`), хотя сами от этого ещё не успели испортиться.
  Наивная модель принимает высокий этилен на тесте за признак гниения и ошибается.

Как решается проблема:
  1. Нормализация этилена к базовой температуре 4°C:
       log_gas = log(ethylene) - slope * (temperature - 4)
     где `slope` оценивается через Ridge на обучающем фолде.
  2. Разделение эффекта прогрева:
     На обучении добавляем признак `warm = max(0, temperature - 5)`, чтобы модель
     «списала» на него температурный артефакт. На инференсе (и валидации) ставим
     `warm = 0` — получаем контрфактический прогноз «как в холодильнике».
  3. Байесовское сглаживание числа пятен (`spots`):
     Число пятен — шумный счётчик. Обучаем PoissonRegressor для ожидаемого числа
     пятен и пересчитываем апостериорное среднее и E[log(lambda)] (Гамма-Пуассон).
  4. Ансамбль из 20 логистических регрессий (3 стратифицированных 5-фолдовых разбиения
     + 1 групповое разбиение по `storage_days`).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import digamma
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"


def build_features(frame: pd.DataFrame, tr_idx: np.ndarray):
    """
    Строит две матрицы признаков:
      - X_train_design: с реальным признаком прогрева `warm` (для обучения)
      - X_cold_design:  с `warm = 0` (для контрфактического холодного прогноза)
    Все параметры трансформаций обучаются строго на `tr_idx` (без утечки).
    """
    x = pd.get_dummies(frame.drop(columns=["id"]), dtype=float)

    # 1. Приводим log(ethylene) к стандартной температуре 4°C
    log_eth = np.log(x.pop("ethylene"))
    x["log_spots"] = np.log1p(x["spots"])

    temp_col = x.columns.get_loc("temperature")
    slope = Ridge(alpha=1.0).fit(x.iloc[tr_idx], log_eth.iloc[tr_idx]).coef_[temp_col]
    x["log_gas"] = log_eth - slope * (x["temperature"] - 4.0)

    # 2. Заменяем сырую температуру на индикатор прогрева выше 5°C
    x["warm"] = np.maximum(0.0, x.pop("temperature").to_numpy() - 5.0)

    scaler = StandardScaler().fit(x.iloc[tr_idx])
    x_train_design = scaler.transform(x)

    # Контрфактический «холодный» дизайн для инференса: убираем эффект тёплого цеха
    x_cold = x.copy()
    x_cold["warm"] = 0.0
    x_cold_design = scaler.transform(x_cold)

    # 3. Байесовская модель Пуассона-Гамма для числа тёмных пятен (spots)
    spots = frame["spots"].to_numpy(dtype=float)
    # Исключаем сами пятна (spots, log_spots) и warm при оценке ожидаемого числа пятен
    drop_cols = [x.columns.get_loc(c) for c in ("spots", "log_spots", "warm")]
    indep = np.delete(x_cold_design, drop_cols, axis=1)

    poisson = PoissonRegressor(alpha=0.02, max_iter=500).fit(indep[tr_idx], spots[tr_idx])
    mu = np.clip(poisson.predict(indep), 0.04, 100.0)
    dispersion = max(0.02, np.sum((spots[tr_idx] - mu[tr_idx]) ** 2 - mu[tr_idx]) / np.sum(mu[tr_idx] ** 2))
    shape = 1.0 / dispersion
    rate = 1.0 + shape / mu

    # Апостериорное среднее и E[log(lambda)] интенсивности пятен
    posterior = np.column_stack([(shape + spots) / rate, digamma(shape + spots) - np.log(rate)])
    posterior = 0.5 * StandardScaler().fit(posterior[tr_idx]).transform(posterior)

    return np.column_stack([x_train_design, posterior]), np.column_stack([x_cold_design, posterior])


def main():
    parser = argparse.ArgumentParser(description="Задача 02: Новая линия (яблоки)")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    n_train = len(train)
    y = train["spoiled"].to_numpy()

    # Объединяем признаки для единого one-hot кодирования (статистики считаются только по tr_idx)
    full_x = pd.concat([train.drop(columns=["spoiled"]), test], ignore_index=True)

    # Холодная подвыборка train, взвешенная под распределение сортов и сроков в test
    cold_mask = (train["temperature"] <= 6) & (train["storage_days"] >= 10)
    cells = full_x["variety"] + "_" + (full_x["storage_days"] // 10).astype(str)
    test_dist = cells[n_train:].value_counts(normalize=True)
    cold_dist = cells[:n_train][cold_mask].value_counts(normalize=True)
    eval_weights = cells[:n_train][cold_mask].map(test_dist / cold_dist).fillna(1.0)

    # 4 схемы разбиения × 5 фолдов = ансамбль из 20 моделей
    splits = {
        "seed_1723": list(StratifiedKFold(5, shuffle=True, random_state=1723).split(train, y)),
        "seed_2011": list(StratifiedKFold(5, shuffle=True, random_state=2011).split(train, y)),
        "seed_9871": list(StratifiedKFold(5, shuffle=True, random_state=9871).split(train, y)),
        "group_day": list(GroupKFold(5).split(train, y, groups=train["storage_days"])),
    }

    test_preds = []
    for name, folds in splits.items():
        oof = np.zeros(n_train)
        for tr_idx, va_idx in folds:
            x_tr_design, x_cold_design = build_features(full_x, tr_idx)
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(x_tr_design[tr_idx], y[tr_idx])
            preds = clf.predict_proba(x_cold_design)[:, 1]
            oof[va_idx] = preds[va_idx]
            test_preds.append(preds[n_train:])

        auc = roc_auc_score(y[cold_mask], oof[cold_mask], sample_weight=eval_weights)
        print(f"Схема {name:10s} | холодный взвешенный ROC-AUC: {auc:.5f}")

    final_probs = np.mean(test_preds, axis=0)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "spoiled": final_probs}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(final_probs)} строк)")


if __name__ == "__main__":
    main()
