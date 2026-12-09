"""
Задача 03: Салют (Accuracy, результат Datanto: 98.64)
=====================================================

Главная идея (3D-геометрия + Semi-Supervised EM):
  Три заряда срабатывают одновременно в одной неизвестной точке (x0, y0, z0).
  К моменту съёмки искры от трёх зарядов образуют три концентрические сферы
  с равноотстоящими радиусами:

      R_k = r0 + k * step,    k ∈ {0, 1, 2}

  Яркость и цвет искр почти не несут информации о номере заряда — вся физика
  заключается в расстоянии каждой искры от центра вспышки (x0, y0, z0).

Как работает алгоритм:
  1. На размеченных точках (train) методом наименьших квадратов находим
     5 геометрических параметров: центр (x0, y0, z0), базовый радиус r0 и шаг step.
  2. Оцениваем стандартное отклонение sigma разлёта вокруг сфер.
  3. Запускаем 10 шагов Semi-Supervised EM:
     - E-шаг: вычисляем мягкие вероятности принадлежности каждой тестовой искры
       к сферам 0, 1, 2 через гауссовский softmax по невязкам радиуса.
     - M-шаг: уточняем центр, радиусы и sigma сразу по train (вес 1.0)
       и test (вес 0.24 * апостериорная вероятность).
  4. Предсказываем для каждой тестовой искры ближайшую сферу (argmax вероятности).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import softmax
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"
XYZ = ["x", "y", "z"]


def shell_residuals(params: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Возвращает матрицу невязок формы (N, 3):
      residual[i, k] = ||points[i] - center|| - (r0 + k * step)
    """
    center = params[:3]
    r0, step = params[3], params[4]
    radii = np.linalg.norm(points - center, axis=1)
    shell_radii = r0 + step * np.arange(3)
    return radii[:, None] - shell_radii[None, :]


def fit_and_predict_shells(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_unlabeled: np.ndarray,
    x_eval: np.ndarray,
    em_steps: int = 10,
    unlabeled_weight: float = 0.24,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Оценивает концентрические сферы (train + semi-supervised EM по test)."""
    n_train = len(x_train)
    one_hot_train = np.eye(3)[y_train]

    # Шаг 1: начальная подгонка 5 параметров строго по train
    p0 = np.r_[x_train.mean(axis=0), 14.0, 5.0]
    params = least_squares(
        lambda p: shell_residuals(p, x_train)[np.arange(n_train), y_train],
        p0,
    ).x
    sigma = float(np.sqrt(np.mean(shell_residuals(params, x_train)[np.arange(n_train), y_train] ** 2)))

    # Шаг 2: Semi-Supervised EM (уточняем центр и радиусы с помощью неразмеченного облака)
    all_points = np.vstack([x_train, x_unlabeled])
    for _ in range(em_steps):
        res_u = shell_residuals(params, x_unlabeled)
        posterior_u = softmax(-0.5 * (res_u / sigma) ** 2, axis=1)

        weights = np.vstack([one_hot_train, unlabeled_weight * posterior_u])
        sqrt_w = np.sqrt(weights)

        params = least_squares(
            lambda p: (sqrt_w * shell_residuals(p, all_points)).ravel(),
            params,
        ).x
        res_all = shell_residuals(params, all_points)
        sigma = float(np.sqrt(np.sum(weights * res_all ** 2) / np.sum(weights)))

    # Шаг 3: вероятности классов для x_eval
    probs = softmax(-0.5 * (shell_residuals(params, x_eval) / sigma) ** 2, axis=1)
    return probs, params, sigma


def main():
    parser = argparse.ArgumentParser(description="Задача 03: Салют")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    x_all_train = train[XYZ].to_numpy(dtype=float)
    y_all_train = train["charge"].to_numpy(dtype=int)
    x_test = test[XYZ].to_numpy(dtype=float)

    # Повторная 5x5 стратифицированная кросс-валидация
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1439)
    accs = []
    for tr_idx, va_idx in cv.split(x_all_train, y_all_train):
        probs, _, _ = fit_and_predict_shells(
            x_all_train[tr_idx], y_all_train[tr_idx], x_test, x_all_train[va_idx]
        )
        accs.append(accuracy_score(y_all_train[va_idx], probs.argmax(axis=1)))
    print(f"5x5 RepeatedStratifiedKFold Accuracy: {np.mean(accs):.5f}")

    # Финальное обучение на всём train + test (EM)
    test_probs, params, sigma = fit_and_predict_shells(x_all_train, y_all_train, x_test, x_test)
    print(
        f"Центр вспышки: ({params[0]:.2f}, {params[1]:.2f}, {params[2]:.2f}), "
        f"радиусы: {params[3]:.2f}, {params[3] + params[4]:.2f}, {params[3] + 2 * params[4]:.2f} м "
        f"(sigma={sigma:.3f} м)"
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "charge": test_probs.argmax(axis=1)}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(test_probs)} строк)")


if __name__ == "__main__":
    main()
