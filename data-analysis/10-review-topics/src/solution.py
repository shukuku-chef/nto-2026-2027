"""
Задача 10: Отзывы о кафе и ресторанах (Accuracy, результат Datanto: 72.08)
==========================================================================

Главная идея (многоуровневые текстовые признаки + ансамбль трансформеров):
  Нужно определить главную тему каждого отзыва (6 классов: еда, сервис, цены,
  атмосфера, время ожидания, общее впечатление).

  Решение состоит из двух уровней:
  1. Сильный локальный CPU-классификатор (работает за ~5 секунд на ноутбуке):
     - Word TF-IDF (1–2-граммы)
     - Char TF-IDF (`char_wb`, 3–5-граммы) — ловит опечатки и морфологию
     - Prefix TF-IDF (первые 5 букв каждого слова — быстрый псевдостемминг)
     - Тематические словари корней по 6 классам (отдельно для всего отзыва,
       первых 100 символов и последних 100 символов — часто главная мысль в конце!)
     - Длина отзыва и оценка (`rating`).
     Обучается `LinearSVC` на 5-фолдовом `StratifiedGroupKFold` (группировка по
     нормализованному тексту, чтобы почти одинаковые отзывы не протекали между фолдами).
  2. Ансамбль предобученных трансформеров (GPU-этап, см. `src/encoders_colab.py`):
     Если передать сохранённые OOF/test вероятности энкодеров (`ruRoberta-large`,
     `bge-m3` и др.) через `--encoder-npz`, скрипт обучает мета-классификатор
     (LogisticRegression) поверх их вероятностей — именно ансамбль энкодеров
     обеспечил итоговый результат 72.08 на Datanto!

Запуск (локальный CPU-пайплайн):
  python src/solution.py

Запуск ансамбля с выходами GPU-энкодеров:
  python src/solution.py --encoder-npz model1.npz model2.npz --output sub.csv
"""

from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK_DIR / "data"

# Тематические корни для 6 классов из topics.csv
TOPIC_ROOTS = [
    "вкус блюд кухн напит ед[ауые] куша поес пицц суши ролл бургер мяс шашлык рыб стейк суп салат десерт кофе чай завтрак обед ужин готов повар порци меню свеж холодн горяч пересол суховат сочн коктейл пив торт хлеб сыр начинк выпеч хинкал хачапур",
    "персонал обслуж официант сотрудник вежлив приветлив хам груб администратор менеджер бармен барист внимател гостеприим кассир девушка парень управляющ встретил обслужил дружелюб доброжелатель обращен улыб",
    "цен[ауыое] ценник дорог дешев стоим бюджет денег деньг прайс переплат доступн приемлем адекватн соотношен скидк рубл руб\\b недешев ценам ценах",
    "атмосфер интерьер уют расположе дизайн веранд террас зал помещен обстановк музык тих шумн красив комфорт чистот грязн туалет диван столик вид[ауыо]? декор тесно парковк просторно света центр локаци",
    "жда ожида долг[оаи] длительн очеред задерж минут полчас часа часов быстр[оы] медлен опозд своеврем вовремя принесли несли неслись ожидани",
    "рекоменд совету понравил отлично супер класс лучш восторг вернем вернус замечательн посетит приходите хорош прекрасно великолепн",
]
TOPIC_PATTERNS = [re.compile(r"\b(?:" + "|".join(r.split()) + r")", re.I) for r in TOPIC_ROOTS]


def extract_lexicon_features(df: pd.DataFrame) -> np.ndarray:
    """Считает совпадения с 6 тематическими словарями (весь текст, начало, конец) + длина + рейтинг."""
    rows = []
    for text, rating in zip(df["text"].fillna(""), df["rating"]):
        s = str(text).lower().replace("ё", "е")
        sections = (s, s[:100], s[-100:])
        counts = [np.log1p(len(pat.findall(sec))) for sec in sections for pat in TOPIC_PATTERNS]
        rows.append(counts + [np.log1p(len(s)), float(rating)])
    return np.asarray(rows, dtype=np.float32)


def word_prefixes(series: pd.Series) -> pd.Series:
    """Оставляет первые 5 букв каждого слова (простой и быстрый псевдостемминг)."""
    return series.map(lambda s: " ".join(tok[:5] for tok in re.findall(r"\w+", s)))


def fit_and_predict_cpu(tr_df: pd.DataFrame, va_df: pd.DataFrame) -> np.ndarray:
    """Обучает LinearSVC на word + char + prefix TF-IDF и тематических признаках."""
    ta = tr_df["text"].fillna("").str.lower().str.replace("ё", "е")
    tb = va_df["text"].fillna("").str.lower().str.replace("ё", "е")

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=100000, dtype=np.float32)
    p_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    scaler = StandardScaler()

    X_tr = hstack([
        w_vec.fit_transform(ta),
        c_vec.fit_transform(ta),
        p_vec.fit_transform(word_prefixes(ta)),
        csr_matrix(0.16 * scaler.fit_transform(extract_lexicon_features(tr_df))),
    ])
    X_va = hstack([
        w_vec.transform(tb),
        c_vec.transform(tb),
        p_vec.transform(word_prefixes(tb)),
        csr_matrix(0.16 * scaler.transform(extract_lexicon_features(va_df))),
    ])

    clf = LinearSVC(C=0.85, dual=True, random_state=48).fit(X_tr, tr_df["topic"].to_numpy())
    return clf.predict(X_va)


def stack_encoders(npz_paths: list[Path], y_train: np.ndarray, groups: pd.Series) -> np.ndarray:
    """Обучает мета-классификатор (LogisticRegression) поверх OOF-вероятностей трансформеров."""
    oof_list, test_list = [], []
    for path in npz_paths:
        d = np.load(path, allow_pickle=False)
        oof_list.append(d["oof"])
        test_list.append(d["test"])
        print(f"  Энкодер {path.name}: OOF Accuracy = {accuracy_score(y_train, d['oof'].argmax(axis=1)):.5f}")

    X_oof = np.hstack(oof_list)
    X_test = np.hstack(test_list)

    meta_oof = np.zeros_like(oof_list[0])
    meta_test = np.zeros_like(test_list[0])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in sgkf.split(X_oof, y_train, groups):
        meta = LogisticRegression(C=0.5, max_iter=1000).fit(X_oof[tr_idx], y_train[tr_idx])
        meta_oof[va_idx] = meta.predict_proba(X_oof[va_idx])
        meta_test += meta.predict_proba(X_test) / 5.0

    print(f"Мета-ансамбль энкодеров OOF Accuracy: {accuracy_score(y_train, meta_oof.argmax(axis=1)):.5f}")
    return meta_test.argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description="Задача 10: Отзывы о ресторанах")
    parser.add_argument("--encoder-npz", type=Path, nargs="*", default=None, help="Файлы .npz (oof/test) из encoders_colab.py")
    parser.add_argument("--output", type=Path, default=None, help="Куда сохранить CSV с прогнозом")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    groups = train["text"].fillna("").str.lower().str.replace(r"\W+", "", regex=True)

    if args.encoder_npz:
        preds = stack_encoders(args.encoder_npz, train["topic"].to_numpy(), groups)
    else:
        accs = []
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=27)
        for tr_idx, va_idx in sgkf.split(train, train["topic"], groups):
            p = fit_and_predict_cpu(train.iloc[tr_idx], train.iloc[va_idx])
            accs.append(accuracy_score(train.iloc[va_idx]["topic"], p))
        print(f"4-fold StratifiedGroupKFold Accuracy (CPU LinearSVC): {np.mean(accs):.5f}")
        preds = fit_and_predict_cpu(train, test)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "topic": preds}).to_csv(args.output, index=False)
        print(f"Сохранено: {args.output} ({len(preds)} строк)")


if __name__ == "__main__":
    main()
