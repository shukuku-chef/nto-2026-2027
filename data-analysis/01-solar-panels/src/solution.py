"""
Задача 01: Солнечные панели (MAE, результат Datanto: 93.70)
==========================================================

Главная идея:
  Выработка солнечной панели подчиняется физике астрономии и метеорологии.
  Вместо «чёрного ящика» строим компактную физическую формулу с 14 параметрами:

    E = capacity_kw * sin(alpha)^gamma
                    * (1 - a * cloud^b)
                    * (1 + temp_coef * (temp_c - 15))
                    * k_school

  где:
    - sin(alpha) — синус высоты Солнца над горизонтом на 56° с.ш.
    - cloud      — облачность (0..1), ослабляет поток света нелинейно
    - temp_c     — температура воздуха (при нагреве КПД панелей падает)
    - k_school   — индивидуальный коэффициент каждой из 6 школ (угол/ориентация крыши)

  Параметры подбираем робастной регрессией (soft_l1 — близко к целевой метрике MAE)
  с итеративным взвешиванием по масштабу шума (IRLS): при большей выработке разброс выше.

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"
LATITUDE_RAD = np.deg2rad(56.0)  # По условию город находится на 56° с.ш.


def extract_arrays(df: pd.DataFrame):
    """Извлекает числовые массивы признаков для физической модели."""
    day_of_year = pd.to_datetime(df["date"]).dt.day_of_year.to_numpy(dtype=float)
    hour = df["hour"].to_numpy(dtype=float)
    cloud = df["cloud_cover"].to_numpy(dtype=float) / 100.0
    temp_c = df["temp_c"].to_numpy(dtype=float)
    capacity_kw = df["capacity_kw"].to_numpy(dtype=float)
    school_idx = df["site_id"].str[1:].astype(int).to_numpy() - 1  # S01..S06 -> 0..5
    return day_of_year, hour, cloud, temp_c, capacity_kw, school_idx


def predict_physics(arrays, params: np.ndarray) -> np.ndarray:
    """
    Прямой расчёт выработки (кВт·ч) по вектору параметров:
      params[0]    — день летнего солнцестояния (~172)
      params[1]    — час солнечного полдня (~12)
      params[2]    — амплитуда склонения Солнца (~0.41 рад ≈ 23.4°)
      params[3]    — широта (фиксируем 56° с.ш.)
      params[4]    — показатель степени высоты Солнца (gamma)
      params[5..6] — параметры ослабления облачностью: (1 - a * cloud^b)
      params[7]    — температурный коэффициент КПД
      params[8:14] — индивидуальные множители 6 школ
    """
    day, hour, cloud, temp_c, capacity_kw, school_idx = arrays

    # 1. Астрономия: склонение Солнца и часовой угол
    declination = params[2] * np.cos(2.0 * np.pi * (day - params[0]) / 365.0)
    hour_angle = (hour - params[1]) * np.pi / 12.0

    # 2. Синус высоты Солнца над горизонтом (ночью = 0)
    sin_altitude = np.maximum(
        0.0,
        np.sin(params[3]) * np.sin(declination)
        + np.cos(params[3]) * np.cos(declination) * np.cos(hour_angle),
    )

    # 3. Полная физическая формула выработки
    cloud_factor = 1.0 - params[5] * (cloud ** params[6])
    temp_factor = 1.0 + params[7] * (temp_c - 15.0)
    school_factor = params[8:14][school_idx]

    return capacity_kw * (sin_altitude ** params[4]) * cloud_factor * temp_factor * school_factor


def fit_physics_model(train_df: pd.DataFrame) -> np.ndarray:
    """Подбирает параметры физической модели с помощью IRLS + soft_l1."""
    arrays = extract_arrays(train_df)
    y = train_df["energy_kwh"].to_numpy(dtype=float)

    # Начальное приближение и физически осмысленные границы параметров
    p0 = np.r_[172.0, 12.0, np.deg2rad(23.44), LATITUDE_RAD, 1.0, 0.75, 1.0, 0.0, np.ones(6)]
    low = np.r_[150.0, 10.0, 0.20, LATITUDE_RAD - 1e-6, 0.5, 0.20, 0.4, -0.02, np.full(6, 0.5)]
    high = np.r_[190.0, 14.0, 0.65, LATITUDE_RAD + 1e-6, 2.5, 1.00, 4.0, +0.02, np.full(6, 2.0)]

    # 3 итерации взвешивания: шум растёт пропорционально предсказанной выработке
    params = p0.copy()
    scale = np.full(len(y), 0.15)
    for _ in range(3):
        res = least_squares(
            lambda q: (predict_physics(arrays, q) - y) / scale,
            params,
            bounds=(low, high),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=120,
        )
        params = res.x
        scale = 0.025 + 0.06 * predict_physics(arrays, params)

    return params


def cross_validate(train_df: pd.DataFrame) -> float:
    """5-фолдовая проверка с группировкой по дате (чтобы погода одного дня не протекала)."""
    maes = []
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(train_df, groups=train_df["date"]):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        params = fit_physics_model(tr)
        preds = predict_physics(extract_arrays(va), params)
        maes.append(np.mean(np.abs(preds - va["energy_kwh"].to_numpy())))
    mean_mae = float(np.mean(maes))
    print(f"5-fold GroupKFold(date) MAE: {mean_mae:.5f} кВт·ч  (фолды: {np.round(maes, 5)})")
    return mean_mae


def main():
    parser = argparse.ArgumentParser(description="Задача 01: Солнечные панели")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    cross_validate(train)

    params = fit_physics_model(train)
    print(
        f"Оценённые параметры: полдень={params[1]:.2f}ч, gamma={params[4]:.3f}, "
        f"облачность=(a={params[5]:.3f}, b={params[6]:.3f}), темп.коэф={params[7]:.5f}"
    )

    preds = predict_physics(extract_arrays(test), params)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "energy_kwh": preds}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(preds)} строк)")


if __name__ == "__main__":
    main()
