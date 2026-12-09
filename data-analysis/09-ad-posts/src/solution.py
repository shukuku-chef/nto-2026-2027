"""
Задача 09: Рекламный пост (ROC-AUC, результат Datanto: 91.80)
=============================================================

Главная идея (PU-learning + бленд с zero-shot LLM):
  В `train.csv` метка `is_ad = 1` стоит ТОЛЬКО у постов с явной маркировкой рекламы
  (`erid`, ИНН и т.д.), а `is_ad = 0` содержит как обычные посты, так и скрытую /
  нативную рекламу без маркировки! При этом `test.csv` размечен ИИ-экспертом,
  который видит ЛЮБУЮ рекламу (и явную, и скрытую).

  Это классическая задача PU-обучения (Positive-Unlabeled):
  1. Семантическая очистка текста:
     Удаляем слова-маркеры (`erid`, `инн`, `огрн`, `utm_...`), чтобы модель не
     заучивала следы маркировки, а училась понимать смысл рекламного поста.
  2. Оценка склонности канала к маркировке (Elkan-Noto propensity):
     Некоторые каналы маркируют почти всю рекламу, другие — почти никогда.
     Обучаем базового «учителя» (OOF LogisticRegression с группировкой по каналам)
     и для каждого канала оцениваем `e_c = P(маркирован | реклама, канал c)`.
  3. Мягкие PU-таргеты для немаркированных постов (`is_ad = 0`):
     Вероятность того, что немаркированный пост на самом деле реклама:
       q = clip( p * (1 - e) / (e * (1 - p)), 0, 0.75 )
     Обучаем взвешенную логистическую регрессию с мягкими метками `q`.
  4. Комбинированный скор:
     Смешиваем ранги базовой текстово-метаданной модели (TF-IDF + 14 рекламных регексов
     + статистика просмотров) и PU-модели (70/30).
     Если переданы zero-shot логиты LLM (`--llm-scores`, см. `src/llm_scorer_colab.py`),
     добавляем их в бленд — именно LLM-ридер находит скрытую нативную рекламу и
     поднимает результат с 89.66 до 91.80!

Запуск (локальный CPU-пайплайн):
  python src/solution.py

Запуск с блендом LLM-скоров (полученных в Colab через llm_scorer_colab.py):
  python src/solution.py --llm-scores path/to/qwen_scores.npz --output sub.csv
"""

from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"

ADMIN_RE = re.compile(r"\b(?:erid|инн|огрн|рекламодатель|ооо|самозанятый)\b\s*[:№#]?\s*[a-zа-я0-9_.-]*|[?&]utm_[^\s&]*", re.I)
URL_RE = re.compile(r"(https?://|www\.)([\w.-]+)([^\s]*)", re.I)

AD_PATTERNS = [
    r"https?://", r"t\.me/", r"скидк|промокод|акци[яию]|распродаж",
    r"купить|заказать|заказывай|приобрет", r"подписывай|подпишись|переходите|переходи|по ссылке",
    r"оформить|бесплатн|регистриру|записывай|успей", r"рубл|руб\b|₽|цена|стоимость",
    r"\d+%", r"инн|ооо|рекламодатель|erid|партнерск", r"адрес|телефон|доставка",
    r"!", r"\?", r"@\w+", r"#\w+",
]


def clean_text(value: str) -> str:
    """Нормализует регистр/букву ё и обрезает сверхдлинные посты (начало + конец)."""
    s = str(value).lower().replace("ё", "е")
    return s[:1800] + " " + s[-900:] if len(s) > 2800 else s


def semantic_text(value: str) -> str:
    """Убирает следы маркировки (erid/ИНН/utm) и оставляет домен ссылок + 6-буквенные основы."""
    s = ADMIN_RE.sub(" ", clean_text(value))
    s = URL_RE.sub(lambda m: " сайт " + m.group(2).replace(".", "_") + " ", s)
    return " ".join(tok[:6] for tok in re.findall(r"[а-яa-z]{2,}|[₽%!?@]", s))


def meta_features(df: pd.DataFrame) -> np.ndarray:
    """Числовые метапризнаки поста: длина, просмотры, охват и 14 рекламных регексов."""
    s = df["text"].fillna("").str.lower()
    cols = [
        np.log1p(s.str.len()),
        np.log1p(df["views"]),
        np.log1p(df["views"] / df["channel_subscribers"].clip(lower=1)),
    ]
    cols.extend(np.log1p(s.str.count(p)) for p in AD_PATTERNS)
    return np.column_stack(cols)


def to_rank(scores: np.ndarray) -> np.ndarray:
    """Преобразует оценки в равномерный ранг (0, 1) — устойчиво для ROC-AUC и бленда."""
    return rankdata(scores) / (len(scores) + 1.0)


def estimate_pu_targets(X_sem, df: pd.DataFrame) -> np.ndarray:
    """
    Оценивает мягкие PU-вероятности q для немаркированных постов (is_ad=0)
    через поправку на склонность каждого канала к маркировке рекламы.
    """
    y = df["is_ad"].to_numpy()
    teacher = np.zeros(len(y))
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=716)
    for tr_i, va_i in sgkf.split(X_sem, y, df["channel"]):
        clf = LogisticRegression(C=7.0, solver="liblinear", max_iter=500, random_state=9)
        clf.fit(X_sem[tr_i], y[tr_i])
        teacher[va_i] = clf.predict_proba(X_sem[va_i])[:, 1]

    # Склонность канала e_c = P(маркировано | похоже на рекламу, канал c)
    pos = y == 1
    mass = np.maximum(teacher - 0.25, 0.0)
    stats = pd.DataFrame({"ch": df["channel"].to_numpy(), "marked": mass * pos, "all": mass}).groupby("ch").sum()
    global_e = stats["marked"].sum() / max(stats["all"].sum(), 1e-6)
    propensity = (stats["marked"] + 8.0 * global_e) / (stats["all"] + 8.0)
    e = df["channel"].map(propensity).fillna(global_e).to_numpy()

    # Формула Elkan-Noto для вероятности пропущенной рекламы среди немаркированных
    missed = np.clip(teacher * (1.0 - e) / (e * np.maximum(1.0 - teacher, 0.025)), 0.0, 0.75)
    return np.where(pos, 1.0, missed)


def fit_and_predict_cpu(tr_df: pd.DataFrame, va_df: pd.DataFrame) -> np.ndarray:
    """Обучает базовую модель (TF-IDF + мета) и PU-модель, возвращает их бленд 70/30."""
    y_tr = tr_df["is_ad"].to_numpy()

    # 1. Базовая модель: word TF-IDF + char TF-IDF + метапризнаки
    tr_clean = tr_df["text"].fillna("").map(clean_text)
    va_clean = va_df["text"].fillna("").map(clean_text)

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000, dtype=np.float32)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000, dtype=np.float32)
    scaler = StandardScaler()

    X_base_tr = hstack([w_vec.fit_transform(tr_clean), c_vec.fit_transform(tr_clean), csr_matrix(0.25 * scaler.fit_transform(meta_features(tr_df)))])
    X_base_va = hstack([w_vec.transform(va_clean), c_vec.transform(va_clean), csr_matrix(0.25 * scaler.transform(meta_features(va_df)))])

    base_clf = LogisticRegression(C=6.0, solver="liblinear", max_iter=500, random_state=42).fit(X_base_tr, y_tr)
    base_rank = to_rank(base_clf.decision_function(X_base_va))

    # 2. Семантическая PU-модель (без erid/ИНН, с мягкими таргетами)
    sem_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=115000, dtype=np.float32)
    X_sem_tr = sem_vec.fit_transform(tr_df["text"].fillna("").map(semantic_text))
    X_sem_va = sem_vec.transform(va_df["text"].fillna("").map(semantic_text))

    q = estimate_pu_targets(X_sem_tr, tr_df)
    neg = y_tr == 0
    X_pu = vstack([X_sem_tr, X_sem_tr[neg]], format="csr")
    y_pu = np.concatenate([y_tr, np.ones(neg.sum())])
    w_pu = np.concatenate([np.where(neg, 1.0 - q, 1.0), q[neg]])

    pu_clf = LogisticRegression(C=8.0, solver="liblinear", max_iter=500, random_state=9).fit(X_pu, y_pu, sample_weight=w_pu)
    pu_rank = to_rank(pu_clf.decision_function(X_sem_va))

    return 0.70 * base_rank + 0.30 * pu_rank


def main():
    parser = argparse.ArgumentParser(description="Задача 09: Рекламный пост")
    parser.add_argument("--llm-scores", type=Path, default=None, help="Необязательный .npz с логитами LLM (из llm_scorer_colab.py)")
    parser.add_argument("--llm-weight", type=float, default=0.35, help="Вес LLM-логитов в бленде")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    # Валидация с группировкой по каналам (4 фолда — имитация новых каналов)
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    aucs = []
    for tr_idx, va_idx in sgkf.split(train, train["is_ad"], train["channel"]):
        preds = fit_and_predict_cpu(train.iloc[tr_idx], train.iloc[va_idx])
        aucs.append(roc_auc_score(train.iloc[va_idx]["is_ad"], preds))
    print(f"4-fold StratifiedGroupKFold(channel) ROC-AUC (CPU PU-модель): {np.mean(aucs):.5f}")

    # Финальное предсказание на test
    test_score = fit_and_predict_cpu(train, test)

    if args.llm_scores is not None:
        llm = np.load(args.llm_scores, allow_pickle=False)
        llm_series = pd.Series(llm["raw"], index=llm["ids"]).reindex(test["id"]).to_numpy()
        # Объединяем в лог-шкале (логиты CPU-модели + z-нормированные логиты LLM)
        cpu_logit = logit(np.clip(test_score, 1e-4, 1.0 - 1e-4))
        llm_z = (llm_series - np.mean(llm_series)) / (np.std(llm_series) + 1e-6)
        test_score = expit(cpu_logit + args.llm_weight * llm_z)
        print(f"Добавлен бленд с LLM ({args.llm_scores.name}, вес={args.llm_weight})")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "is_ad": test_score}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(test_score)} строк)")


if __name__ == "__main__":
    main()
