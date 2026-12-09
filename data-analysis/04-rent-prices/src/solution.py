"""
Задача 04: Цена аренды (MAPE, результат Datanto: 85.95)
=======================================================

Главная идея:
  Временная задача: train — месяцы 1–18, test — месяцы 19–24.
  Ключевые наблюдения:
  1. Многие квартиры в test уже сдавались раньше в train (совпадают все 10
     атрибутов: дом, этаж, площадь, комнаты, ремонт, балкон и т.д.).
  2. По повторным объявлениям одних и тех же квартир можно точно оценить
     чистый рыночный тренд роста цен `slope` в лог-шкале (within-unit regression),
     не смешивая инфляцию с изменением структуры объявлений.
  3. Вычитаем тренд `adjusted = log(price) - slope * month` и сводим данные к
     одной строке на уникальную квартиру (чтобы часто сдаваемые квартиры не
     перевешивали при обучении).
  4. Для новых («холодных») квартир обучаем робастную Ridge-регрессию (5 шагов
     IRLS с весами Хьюбера) с сильной регуляризацией эффекта дома (`ridge=25`)
     и поправкой смещения под метрику MAPE (`bias = -Var(err)`).
  5. Прогноз переводим из логарифма, добавляем тренд `slope * month` и округляем
     до ближайших 500 рублей (цены на рынке кратны 500 ₽).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"


def build_design_matrix(df: pd.DataFrame, encoder: OneHotEncoder, cat_weights: np.ndarray):
    """Формирует разреженную матрицу признаков для холодных квартир."""
    area = df["area_m2"].to_numpy(dtype=float)
    numeric = np.column_stack([
        np.log(area / 50.0),
        df["rooms"] - 2,
        df["floor"] == 1,
        df["floor"] == df["floors_total"],
        (df["floor"] - 5) / 10.0,
        (df["floors_total"] - 12) / 10.0,
        df["balcony"],
        (df["metro_min"] - 12) / 10.0,
        (df["year_built"] - 1990) / 20.0,
    ])
    cats = encoder.transform(df[["district", "renovation", "house_id"]]).tocsr()
    return hstack([csr_matrix(numeric), cats.multiply(cat_weights)]).tocsr()


def fit_rent_model(train_df: pd.DataFrame, identity_cols: list[str], house_ridge: float = 25.0) -> dict:
    """Обучает модель инфляционного тренда, словарь повторных квартир и Ridge для новых."""
    tr = train_df.copy()
    tr["unit"] = pd.MultiIndex.from_frame(tr[identity_cols]).to_flat_index()
    tr["log_y"] = np.log(tr["price"].to_numpy(dtype=float))

    # 1. Внутриквартирный темп роста цен (месячная инфляция в лог-шкале)
    unit_grp = tr.groupby("unit")
    dm = tr["month"] - unit_grp["month"].transform("mean")
    dy = tr["log_y"] - unit_grp["log_y"].transform("mean")
    slope = float((dm * dy).sum() / (dm ** 2).sum())

    # 2. Базовый (очищенный от тренда) уровень цены каждой уникальной квартиры
    tr["adjusted"] = tr["log_y"] - slope * tr["month"]
    unit_levels = tr.groupby("unit")["adjusted"].mean()

    # 3. Обучение Ridge на уникальных квартирах (с базовым офсетом 0.75 * log(area/50))
    flat = tr.drop_duplicates("unit").copy()
    y_target = flat["unit"].map(unit_levels).to_numpy() - 0.75 * np.log(flat["area_m2"].to_numpy() / 50.0)

    encoder = OneHotEncoder(handle_unknown="ignore").fit(flat[["district", "renovation", "house_id"]])
    # Веса масштабируют силу L2-регуляризации: район и ремонт слабее (2.0), дом сильнее (1/sqrt(25))
    cat_weights = np.concatenate([
        np.full(len(cats), w)
        for cats, w in zip(encoder.categories_, [2.0, 2.0, 1.0 / np.sqrt(house_ridge)])
    ])
    X = build_design_matrix(flat, encoder, cat_weights)

    # 5 шагов итеративно взвешенного Ridge (робастность к выбросам, приближение к L1/MAPE)
    sample_weights = np.ones(len(y_target))
    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-8)
    for _ in range(5):
        model.fit(X, y_target, sample_weight=sample_weights)
        err = y_target - model.predict(X)
        sample_weights = np.minimum(1.0, 0.20 / np.maximum(np.abs(err), 1e-6))

    # Оптимальная поправка под метрику MAPE при логнормальной ошибке: -Var(err)
    mape_bias = float(-np.var(err))

    return {
        "identity_cols": identity_cols,
        "slope": slope,
        "unit_levels": unit_levels,
        "encoder": encoder,
        "cat_weights": cat_weights,
        "model": model,
        "bias": mape_bias,
    }


def predict_rent(df: pd.DataFrame, state: dict) -> np.ndarray:
    """Строит прогноз цены: память для повторных квартир, Ridge для новых, округление до 500 ₽."""
    ids = pd.MultiIndex.from_frame(df[state["identity_cols"]]).to_flat_index()
    remembered = pd.Series(ids).map(state["unit_levels"]).to_numpy(dtype=float)

    X = build_design_matrix(df, state["encoder"], state["cat_weights"])
    cold_pred = (
        state["model"].predict(X)
        + 0.75 * np.log(df["area_m2"].to_numpy(dtype=float) / 50.0)
        + state["bias"]
    )

    log_base = np.where(np.isfinite(remembered), remembered, cold_pred)
    raw_price = np.exp(log_base + state["slope"] * df["month"].to_numpy(dtype=float))
    return np.round(raw_price / 500.0) * 500.0


def main():
    parser = argparse.ArgumentParser(description="Задача 04: Цена аренды")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    identity_cols = [c for c in test.columns if c not in ("listing_id", "month")]

    # Временная валидация на 4 отсечениях (имитация прогноза на 6 месяцев вперёд)
    mapes = []
    for cutoff in (6, 9, 12, 15):
        tr = train[train["month"] <= cutoff]
        va = train[train["month"].between(cutoff + 1, min(cutoff + 6, 18))]
        state = fit_rent_model(tr, identity_cols)
        pred = predict_rent(va, state)
        mape = float(np.mean(np.abs(pred / va["price"].to_numpy() - 1.0)))
        mapes.append(mape)
        print(f"Отсечение месяц <= {cutoff:2d} -> прогноз {cutoff+1}..{min(cutoff+6,18):2d} | MAPE: {mape:.5f}")
    print(f"Средний MAPE (6, 9, 12): {np.mean(mapes[:3]):.5f}")

    # Финальное обучение на всех 18 месяцах
    state = fit_rent_model(train, identity_cols)
    print(f"Оценённый месячный тренд (slope): +{state['slope']*100:.2f}% / мес")
    preds = predict_rent(test, state)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"listing_id": test["listing_id"], "price": preds}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(preds)} строк)")


if __name__ == "__main__":
    main()
