# Анализ данных (НТО 2026–2027)

Чистые, самодостаточные решения задач 1–10 второго этапа профиля «Анализ данных».
Итоговый подтверждённый результат на платформе Datanto — **817,04 балла**.

> **Быстрая подготовка к защите:** откройте [`DEFENSE_GUIDE.md`](DEFENSE_GUIDE.md) — краткая шпаргалка по всем 10 задачам (главная ловушка, ключевая идея, формулы и ответы на вопросы жюри).

## Сводка всех 10 решений

| № | Задача | Метрика | Балл Datanto | Главная идея решения | Код и разбор |
|---:|---|---|---:|---|---|
| 1 | Солнечные панели | MAE | **93,70** | Физическая астрономическая модель (14 параметров, `soft_l1` + IRLS) | [`01-solar-panels/`](01-solar-panels/README.md) · [`solution.py`](01-solar-panels/src/solution.py) |
| 2 | Новая линия (яблоки) | ROC-AUC | **65,95** | Снятие сдвига по температуре (`log_gas` при 4 °C, `warm=0`) + Гамма-Пуассон для пятен | [`02-apple-sorting/`](02-apple-sorting/README.md) · [`solution.py`](02-apple-sorting/src/solution.py) |
| 3 | Салют | Accuracy | **98,64** | 3 концентрические 3D-сферы с равным шагом $r_0 + k\Delta r$ + Semi-Supervised EM | [`03-fireworks/`](03-fireworks/README.md) · [`solution.py`](03-fireworks/src/solution.py) |
| 4 | Цена аренды | MAPE | **85,95** | Память повторных квартир + внутриквартирный тренд + IRLS Ridge + поправка MAPE + шаг 500 ₽ | [`04-rent-prices/`](04-rent-prices/README.md) · [`solution.py`](04-rent-prices/src/solution.py) |
| 5 | Фальшивые отзывы | ROC-AUC | **72,77** | Dawid-Skene (матрицы ошибок 8 стажёров, переворот `A03`) + 4-кластерный Semi-Supervised EM | [`05-fake-reviews/`](05-fake-reviews/README.md) · [`solution.py`](05-fake-reviews/src/solution.py) |
| 6 | Чеки | Accuracy | **99,68** | Мультиномиальная EM-кластеризация 60 000 чеков + венгерский алгоритм + точная балансировка (DP) | [`06-receipts/`](06-receipts/README.md) · [`solution.py`](06-receipts/src/solution.py) |
| 7 | Кофейни | WAPE | **37,19** | Очистка данных + иерархическая декомпозиция (Empirical Bayes по `seats`/городу) + поправка медианы | [`07-coffee-shops/`](07-coffee-shops/README.md) · [`solution.py`](07-coffee-shops/src/solution.py) |
| 8 | Поддержка | Accuracy | **99,28** | Точная инверсия официальной нейросети `rubert-tiny2` по 10 кандидатам + априор `P(issue\|product)` | [`08-support-tickets/`](08-support-tickets/README.md) · [`solution.py`](08-support-tickets/src/solution.py) |
| 9 | Рекламный пост | ROC-AUC | **91,80** | PU-обучение (Elkan-Noto propensity по каналам) + бленд с zero-shot `Qwen3` | [`09-ad-posts/`](09-ad-posts/README.md) · [`solution.py`](09-ad-posts/src/solution.py) |
| 10 | Отзывы | Accuracy | **72,08** | TF-IDF (word/char/prefix) + словари (начало/конец) + стекинг 5-fold трансформеров (`ruRoberta`, `bge-m3`) | [`10-review-topics/`](10-review-topics/README.md) · [`solution.py`](10-review-topics/src/solution.py) |
| | **Итого** | | **817,04** | | |

## Структура каждой задачи

Каждая папка `01-..` – `10-..` устроена одинаково и полностью самодостаточна:

```text
NN-task-name/
├── README.md        # Понятное объяснение задачи, алгоритма и вопросов на защите
├── statement.md     # Официальное условие задачи
├── data/            # Исходные CSV / модель (для задачи 8)
├── src/
│   └── solution.py  # Главный чистый и самодостаточный скрипт (плюс *_colab.py для GPU-этапа в 9 и 10)
└── submissions/     # Подтверждённые сабмиты Datanto
```

## Полезные файлы

- [`DEFENSE_GUIDE.md`](DEFENSE_GUIDE.md) — шпаргалка для быстрой подготовки к защите по всем 10 задачам
- [`SUBMISSION_INDEX.tsv`](SUBMISSION_INDEX.tsv) — реестр подтверждённых сабмитов с SHA-256
- [`validate.py`](validate.py) — проверка формата сабмитов
- [`requirements.txt`](requirements.txt) — список Python-зависимостей
