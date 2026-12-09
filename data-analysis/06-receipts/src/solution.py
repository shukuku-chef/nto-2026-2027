"""
Задача 06: Чеки (Accuracy, результат Datanto: 99.68)
====================================================

Главная идея (кластеризация 60 000 неразмеченных чеков + точная балансировка):
  В обучении всего 50 размеченных чеков (по 5 на каждый из 10 типов покупателей) —
  на 50 строках обычная модель переобучится. Зато дано 60 000 неразмеченных чеков!
  Разные типы покупателей покупают характерные «корзины» товаров (`p0137`, ...).

Как работает алгоритм (3 чётких этапа):
  1. Мультиномиальная смесь (EM-кластеризация) на 60 000 неразмеченных чеках:
     - Представляем чеки как мешок товаров (`CountVectorizer`).
     - Инициализируем 10 кластеров через TF-IDF -> TruncatedSVD(10) -> KMeans(10).
     - Запускаем EM для мультиномиальной смеси (с лапласовским сглаживанием к фону).
     - Если один кластер выродился, а другой «склеил» два типа — автоматически
       расщепляем самый крупный кластер через локальный KMeans(2).
  2. Привязка кластеров к 10 классам (`labeled.csv`):
     - На 50 размеченных чеках считаем суммарное правдоподобие каждой пары
       (кластер, класс) и находим оптимальную биекцию венгерским алгоритмом
       (`linear_sum_assignment`).
  3. Точная балансировка на неуверенных чеках (`max_prob < 0.9`):
     - В тесте классы сбалансированы (ровно по N/10 чеков каждого типа).
     - Для уверенных чеков (`max_prob >= 0.9`) фиксируем класс, а для оставшихся
       неуверенных чеков вычисляем точные условные маргинальные вероятности
       при фиксированных квотах классов методом динамического программирования
       (Forward-Backward DP) и берём argmax (оптимум под Accuracy).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"
N_CLASSES = 10


def fit_multinomial_mixture(u_counts, seed: int = 42):
    """Обучает 10-компонентную мультиномиальную смесь на 60 000 неразмеченных чеков."""
    # Инициализация: TF-IDF -> SVD(10) -> KMeans(10)
    tfidf = TfidfTransformer().fit_transform(u_counts)
    emb = normalize(TruncatedSVD(n_components=N_CLASSES, random_state=seed).fit_transform(tfidf))
    init_clusters = KMeans(N_CLASSES, n_init=5, random_state=seed).fit_predict(emb)
    resp = np.eye(N_CLASSES)[init_clusters]

    # Фоновое распределение товаров для сглаживания (smoothing_mass = 100)
    background = (np.asarray(u_counts.sum(axis=0)).ravel() + 1.0) / (u_counts.sum() + u_counts.shape[1])

    # До 3 попыток EM: если какой-то кластер выродился, расщепляем крупнейший
    for attempt in range(3):
        for _ in range(80):
            word_counts = u_counts.T @ resp + 100.0 * background[:, None]
            log_theta = np.log(word_counts / word_counts.sum(axis=0))
            log_prior = np.log(resp.mean(axis=0) + 1e-9)

            new_resp = softmax(u_counts @ log_theta + log_prior, axis=1)
            if np.abs(new_resp - resp).mean() < 1e-6:
                resp = new_resp
                break
            resp = new_resp

        mass = resp.sum(axis=0)
        big, small = int(mass.argmax()), int(mass.argmin())
        if mass[small] > 0.5 * mass.mean() or attempt == 2:
            break

        # Расщепление переполненного кластера на два
        big_mask = resp[:, big] > 0.5
        sub_tfidf = TfidfTransformer().fit_transform(u_counts[big_mask])
        sub_emb = normalize(TruncatedSVD(n_components=4, random_state=37).fit_transform(sub_tfidf))
        split_flag = KMeans(2, n_init=8, random_state=37).fit_predict(sub_emb).astype(bool)

        resp[:, big] += resp[:, small]
        resp[:, small] = 0.0
        moved = np.flatnonzero(big_mask)[split_flag]
        resp[moved, small] = resp[moved, big]
        resp[moved, big] = 0.0

    return log_theta, log_prior


def match_clusters_to_labels(l_counts, y_labels: np.ndarray, log_theta: np.ndarray, log_prior: np.ndarray) -> np.ndarray:
    """Находит оптимальное взаимно-однозначное соответствие кластер -> тип покупателя."""
    log_like = l_counts @ log_theta + log_prior
    score_matrix = log_like.T @ np.eye(N_CLASSES)[y_labels]
    src, dst = linear_sum_assignment(-score_matrix)
    mapping = np.empty(N_CLASSES, dtype=int)
    mapping[src] = dst
    return mapping


def balanced_marginals_dp(probs: np.ndarray, required: np.ndarray) -> np.ndarray:
    """
    Точное Forward-Backward ДП: вычисляет апостериорные маргинальные вероятности
    P(y_i = k | sum_j 1[y_j = c] = required[c] для всех c).
    """
    shape = tuple(required + 1)
    states = np.moveaxis(np.indices(shape), 0, -1).reshape(-1, probs.shape[1])

    transitions = []
    for k in range(probs.shape[1]):
        avail = np.flatnonzero(states[:, k] < required[k])
        nxt = states[avail].copy()
        nxt[:, k] += 1
        transitions.append((avail, np.ravel_multi_index(nxt.T, shape)))

    forward = np.zeros((len(probs) + 1, len(states)))
    forward[0, 0] = 1.0
    for i, row in enumerate(probs):
        for w, (src, dst) in zip(row, transitions):
            forward[i + 1, dst] += w * forward[i, src]

    backward = np.zeros_like(forward)
    backward[-1, -1] = 1.0
    for i in range(len(probs) - 1, -1, -1):
        for w, (src, dst) in zip(probs[i], transitions):
            backward[i, src] += w * backward[i + 1, dst]

    total = forward[-1, -1]
    cond = np.stack([
        probs[:, k] * np.einsum("ni,ni->n", forward[:-1, src], backward[1:, dst]) / total
        for k, (src, dst) in enumerate(transitions)
    ], axis=1)
    return cond


def main():
    parser = argparse.ArgumentParser(description="Задача 06: Чеки")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    unlabeled = pd.read_csv(DATA_DIR / "unlabeled.csv")
    labeled = pd.read_csv(DATA_DIR / "labeled.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    vec = CountVectorizer(dtype=np.float64)
    u_counts = vec.fit_transform(unlabeled["items"])
    l_counts = vec.transform(labeled["items"])
    t_counts = vec.transform(test["items"])
    y_lab = labeled["customer_type"].to_numpy()

    print(f"Обучаем мультиномиальную смесь на {len(unlabeled)} неразмеченных чеках ({u_counts.shape[1]} товаров)...")
    log_theta, log_prior = fit_multinomial_mixture(u_counts)

    # 5-фолдовая проверка привязки кластеров на 50 размеченных чеках
    cv_accs = []
    for tr_idx, va_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(y_lab, y_lab):
        mapping = match_clusters_to_labels(l_counts[tr_idx], y_lab[tr_idx], log_theta, log_prior)
        preds = mapping[np.argmax(l_counts[va_idx] @ log_theta + log_prior, axis=1)]
        cv_accs.append(float(np.mean(preds == y_lab[va_idx])))
    print(f"5-fold CV Accuracy на 50 размеченных чеках: {np.mean(cv_accs):.4f}")

    # Финальное сопоставление и вероятности на test
    mapping = match_clusters_to_labels(l_counts, y_lab, log_theta, log_prior)
    probs = softmax(t_counts @ log_theta + log_prior, axis=1)[:, np.argsort(mapping)]

    # Точная балансировка для неуверенных чеков (max_prob < 0.9)
    uncertain = probs.max(axis=1) < 0.9
    preds = probs.argmax(axis=1)
    certain_counts = np.bincount(preds[~uncertain], minlength=N_CLASSES)
    required = len(test) // N_CLASSES - certain_counts

    if required.min() >= 0 and required.sum() == uncertain.sum() and uncertain.sum() > 0:
        cond_probs = balanced_marginals_dp(probs[uncertain], required)
        changed = int(np.sum(cond_probs.argmax(axis=1) != preds[uncertain]))
        preds[uncertain] = cond_probs.argmax(axis=1)
        print(f"Точная балансировка (DP): неуверенных чеков={int(uncertain.sum())}, уточнено={changed}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"receipt_id": test["receipt_id"], "customer_type": preds}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(preds)} строк)")


if __name__ == "__main__":
    main()
