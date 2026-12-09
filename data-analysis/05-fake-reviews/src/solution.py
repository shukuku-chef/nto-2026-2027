"""
Задача 05: Фальшивые отзывы (ROC-AUC, результат Datanto: 72.77)
===============================================================

Главная идея (модель Dawid-Skene + Semi-Supervised EM со смесью профилей):
  Обучающую выборку размечали 8 стажёров (`annotator_id`), причём некоторые
  стажёры ошибаются системно (например, A03 инвертировал метки 0 <-> 1, а A07
  размечает почти случайно). Тестовую выборку проверяли старшие модераторы.

Как решается задача:
  1. Признаки разделяются на:
     - 4 непрерывных (лог длины текста, лог дней после покупки, лог возраста
       аккаунта, доля пятёрок) — моделируются многомерным нормальным распределением;
     - 8 дискретных (оценка, фото, покупка, число отзывов, похожие отзывы, ссылка,
       час, категория) — моделируются независимыми категориальными распределениями.
  2. Каждый из двух истинных классов (настоящий / фальшивый) описывается смесью
     из K = 2 скрытых подпрофилей (итого 4 компоненты).
  3. Одновременно в EM-алгоритме оценивается матрица надёжности каждого стажёра:
       P(метка стажёра = 1 | истинный класс = 0)  и  P(метка стажёра = 1 | истинный класс = 1).
     Это автоматически «переворачивает» инвертированного стажёра и снижает вес шумного.
  4. Semi-Supervised этап: добавляем неразмеченные отзывы из `test.csv` (с весом 0.75)
     в EM-итерации, чтобы точнее оценить распределения признаков, и усредняем логиты
     базовой и semi-supervised моделей (50/50).

Запуск:
  python src/solution.py
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, softmax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"
DISC_SIZES = [5, 8, 2, 30, 13, 2, 24, 6]


def extract_features(df: pd.DataFrame, categories: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Разделяет признаки на непрерывные (для гауссианы) и дискретные (для категориальных)."""
    cont = np.column_stack([
        np.log(df["text_len"].to_numpy(dtype=float)),
        np.log1p(df["days_after_purchase"].to_numpy(dtype=float)),
        np.log1p(df["reviewer_age_days"].to_numpy(dtype=float)),
        df["reviewer_5star_share"].to_numpy(dtype=float) / 100.0,
    ])
    cat_map = {v: i for i, v in enumerate(categories)}
    disc = np.column_stack([
        df["rating"].to_numpy() - 1,
        df["n_photos"].clip(upper=7).to_numpy(),
        df["verified_purchase"].to_numpy(),
        df["reviewer_reviews"].clip(upper=30).to_numpy() - 1,
        df["similar_reviews"].clip(upper=12).to_numpy(),
        df["has_link"].to_numpy(),
        df["hour"].to_numpy(),
        df["category"].map(cat_map).to_numpy(),
    ]).astype(int)
    return cont, disc


def log_component_density(x: np.ndarray, disc: np.ndarray, priors, centers, covs, cat_probs) -> np.ndarray:
    """Вычисляет log P(x, disc, component=k) для всех 2*K компонент смеси."""
    n_comp = len(priors)
    out = np.empty((len(x), n_comp), dtype=float)
    for k in range(n_comp):
        delta = x - centers[k]
        sign, logdet = np.linalg.slogdet(covs[k])
        maha = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(covs[k]), delta)
        ll = np.log(priors[k]) - 0.5 * (logdet + maha)
        for j, probs in enumerate(cat_probs[k]):
            ll += np.log(probs[disc[:, j]])
        out[:, k] = ll
    return out


def m_step(x: np.ndarray, disc: np.ndarray, resp: np.ndarray):
    """M-шаг EM: обновляет веса компонент, средние, ковариации и категориальные частоты."""
    mass = resp.sum(axis=0)
    priors = mass / mass.sum()
    centers = (resp.T @ x) / mass[:, None]
    covs, cat_probs = [], []
    for k in range(resp.shape[1]):
        delta = x - centers[k]
        cov = (delta.T * resp[:, k]) @ delta / mass[k] + np.eye(x.shape[1]) * 0.025
        covs.append(cov)
        freqs = [np.bincount(disc[:, j], weights=resp[:, k], minlength=sz) + 1.5 for j, sz in enumerate(DISC_SIZES)]
        cat_probs.append([f / f.sum() for f in freqs])
    return priors, centers, covs, cat_probs


def fit_and_score(train_df: pd.DataFrame, eval_df: pd.DataFrame, unlabeled_df: pd.DataFrame, K: int = 2) -> np.ndarray:
    """
    Обучает EM-модель с шумом стажёров (Dawid-Skene), затем доуточняет её
    в режиме semi-supervised на unlabeled_df и возвращает логит P(fake=1)/P(fake=0).
    """
    categories = sorted(train_df["category"].unique())
    annot_names = sorted(train_df["annotator_id"].unique())
    n_tr = len(train_df)
    n_tr_u = n_tr + len(unlabeled_df)

    # Единое преобразование train + unlabeled + eval (скейлер обучается только на train)
    all_df = pd.concat([train_df, unlabeled_df, eval_df], ignore_index=True)
    x_raw, disc_all = extract_features(all_df, categories)
    scaler = StandardScaler().fit(x_raw[:n_tr])
    x_all = scaler.transform(x_raw)

    x_tr, disc_tr = x_all[:n_tr], disc_all[:n_tr]
    y_tr = train_df["fake"].to_numpy(dtype=int)
    annot_codes = pd.Categorical(train_df["annotator_id"], categories=annot_names).codes

    # 1. Инициализация надёжности стажёров: проверяем знак корреляции их меток с активностью
    corr = train_df.groupby("annotator_id").apply(
        lambda g: g["fake"].corr(g["reviewer_reviews"]), include_groups=False
    )
    rel = train_df["annotator_id"].map(corr).to_numpy()
    init_p = np.where(rel < 0, 1 - y_tr, y_tr)
    init_p = np.where(np.abs(rel) > 0.12, 0.1 + 0.8 * init_p, 0.5)

    # Делим каждый класс на K подпрофилей по числу отзывов пользователя
    rank = np.argsort(np.argsort(train_df["reviewer_reviews"].to_numpy() + 0.1 * x_tr[:, 1])) / n_tr
    splits = np.exp(-8.0 * (rank[:, None] - (0.5 + np.arange(K)) / K) ** 2)
    splits /= splits.sum(axis=1, keepdims=True)
    resp = np.column_stack([splits * (1.0 - init_p[:, None]), splits * init_p[:, None]])

    # 2. Базовый EM на train (Dawid-Skene + 2K компонент)
    annot_p_pos = np.full((len(annot_names), 2), 0.5)
    for _ in range(100):
        priors, centers, covs, cat_probs = m_step(x_tr, disc_tr, resp)
        joint = log_component_density(x_tr, disc_tr, priors, centers, covs, cat_probs)

        p_fake = resp[:, K:].sum(axis=1)
        for cls_idx, member_w in enumerate((1.0 - p_fake, p_fake)):
            annot_p_pos[:, cls_idx] = (
                (1.0 + np.bincount(annot_codes, weights=member_w * y_tr, minlength=len(annot_names)))
                / (2.0 + np.bincount(annot_codes, weights=member_w, minlength=len(annot_names)))
            )

        label_prob = np.where(y_tr[:, None], annot_p_pos[annot_codes], 1.0 - annot_p_pos[annot_codes])
        joint += np.log(label_prob.repeat(K, axis=1))
        new_resp = softmax(joint, axis=1)
        if np.max(np.abs(new_resp - resp)) < 2e-5:
            resp = new_resp
            break
        resp = new_resp

    # Базовый прогноз на eval
    joint_all = log_component_density(x_all, disc_all, priors, centers, covs, cat_probs)
    base_logit = logsumexp(joint_all[n_tr_u:, K:], axis=1) - logsumexp(joint_all[n_tr_u:, :K], axis=1)

    # 3. Semi-Supervised EM: уточняем распределения с участием неразмеченных отзывов (вес 0.75)
    ss_probs = annot_p_pos.copy()
    ss_joint = joint_all.copy()
    for _ in range(18):
        score = ss_joint[:n_tr_u].copy()
        label_prob = np.where(y_tr[:, None], ss_probs[annot_codes], 1.0 - ss_probs[annot_codes])
        score[:n_tr] += np.log(label_prob.repeat(K, axis=1))
        r = softmax(score, axis=1)

        p_fake = r[:n_tr, K:].sum(axis=1)
        for cls_idx, member_w in enumerate((1.0 - p_fake, p_fake)):
            ss_probs[:, cls_idx] = (
                (1.0 + np.bincount(annot_codes, weights=member_w * y_tr, minlength=len(annot_names)))
                / (2.0 + np.bincount(annot_codes, weights=member_w, minlength=len(annot_names)))
            )

        r[n_tr:] *= 0.75  # вес неразмеченных строк
        priors, centers, covs, cat_probs = m_step(x_all[:n_tr_u], disc_all[:n_tr_u], r)
        ss_joint = log_component_density(x_all, disc_all, priors, centers, covs, cat_probs)

    ss_logit = logsumexp(ss_joint[n_tr_u:, K:], axis=1) - logsumexp(ss_joint[n_tr_u:, :K], axis=1)
    return 0.5 * (base_logit + ss_logit)


def main():
    parser = argparse.ArgumentParser(description="Задача 05: Фальшивые отзывы")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    # Валидация на надёжных стажёрах (без A03 и A07) + проверка инверсии A03
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
    strat_key = train["annotator_id"] + "_" + train["fake"].astype(str)
    good_aucs, inv_aucs = [], []
    for tr_idx, va_idx in cv.split(train, strat_key):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        logits = fit_and_score(tr, va, test)
        good_mask = ~va["annotator_id"].isin(["A03", "A07"])
        inv_mask = va["annotator_id"].eq("A03")
        good_aucs.append(roc_auc_score(va.loc[good_mask, "fake"], logits[good_mask]))
        inv_aucs.append(roc_auc_score(1 - va.loc[inv_mask, "fake"], logits[inv_mask]))

    print(f"5-fold CV ROC-AUC (надёжные стажёры): {np.mean(good_aucs):.5f}")
    print(f"5-fold CV ROC-AUC (инвертированный A03): {np.mean(inv_aucs):.5f}")

    # Финальное предсказание на test
    test_probs = expit(fit_and_score(train, test, test))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "fake": test_probs}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(test_probs)} строк)")


if __name__ == "__main__":
    main()
