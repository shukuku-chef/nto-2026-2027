# НТО 2026–2027 (Профиль «Искусственный интеллект») — Задача 2B «Спроси архив»

Полностью воспроизводимое end-to-end решение задачи QA + Evidence Retrieval по архиву из 142 226 постов городских сообществ Нижегородской области (2024–2026) со строгим соблюдением временного отсечения (`post_date <= asked_at`).

---

## 1. Архитектура итогового решения

Пайплайн состоит из 5 последовательных этапов:

1. **Stage 1 — LLM Query Expansion & Multi-Event Decomposition (`src/stage1_expand_vllm.py`)**
   - Вопросы жителей часто используют иносказания и локальные эвфемизмы («парк с названием альпийской страны» → парк «Швейцария», «подъём по рельсам к крепостной стене» → кремлёвский фуникулёр, «крылатое судно» → «Валдай» / «Метеор», «соседний округ нефтепереработчиков» → Кстово и т.д.).
   - Модель `Qwen/Qwen2.5-7B-Instruct-AWQ` переформулирует вопрос в прямые сущности и генерирует 2–4 поисковых подзапроса (для сложных вопросов о длительности/сравнении — отдельный подзапрос на каждое событие).

2. **Stage 2 — Индексация корпуса, гибридный мульти-поиск и Cross-Encoder Reranking (`src/stage2_index_retrieve_rerank.py`)**
   - Строятся два индекса по всем 142 226 постам корпуса:
     - **Лемматизированный BM25** (разреженная матрица CSR, морфология `pymorphy3` + русские стоп-слова).
     - **Плотный семантический индекс `BAAI/bge-m3`** (float16, 1024-dim, L2-нормализованные векторы).
   - Для каждого вопроса выполняется гибридный поиск (RRF) по исходному вопросу, расшифрованному вопросу и всем подзапросам со **строгой маской `post_date <= asked_at`**.
   - Топ-60 кандидатов переранжируются кросс-энкодером **`BAAI/bge-reranker-v2-m3`** (отдельно по основному вопросу и по каждому подзапросу).
   - Измеренное качество ретривера на `train.csv` (800 вопросов):
     - **Recall@60 (≥1 gold)**: **97.58%** (767 / 786)
     - **Multi-gold Recall@60 (≥2 gold)**: **92.66%** (568 / 613)
     - **Recall@20**: **95.67%**, **Recall@5**: **87.53%**, **Oracle Ceiling (top-30)**: **S = 94.64**.

3. **Stage 3A — Структурированный LLM-ридер + Python-верификатор (`src/stage3_reader_vllm.py`, `src/stage3_reader.py`)**
   - Open-weights модель **`Qwen/Qwen3-8B-AWQ`** через `vLLM` (`max_posts=8`, топ-4 поста до 1000 символов, `max_model_len=6144`, `max_tokens=480`, поле `"answer"` до `"reasoning"` — 0 обрезаний).
   - Посты подаются в хронологическом порядке (`date <= asked_at`) с гарантированным покрытием всех подзапросов из Stage 1.
   - Детерминированный **Python-верификатор** (`compute_verified_answer`) пересчитывает календарные интервалы (`date_diff_days`, `date_diff_full_months`, `date_diff_years`) и арифметические выражения (`python_expr` через безопасный `ast`-парсер), сопоставляет текстовые ответы с вариантами `options` (`a–d`), нормализует русские статусы и валидирует формат через официальный `submission.valid_answer`.

4. **Stage 3B — Точечный аудитор статусов (`src/stage3_status_verify_vllm.py`)**
   - На всех вопросах формата `status`, где Stage 3A предсказал `"done"`, запускается строгий верификатор (`Qwen/Qwen3-8B-AWQ`), проверяющий наличие прямого подтверждения завершения события в прошедшем времени до `asked_at` (устраняет ложные `"done"` на обещанных/перенесённых событиях).

5. **Stage 4 — 5-Fold GroupKFold LightGBM (`LGBMClassifier + LGBMRanker`) + Поиск репостов (`src/stage4_optimize.py`)**
   - Обучается **прямо внутри ноутбука (~75 секунд на CPU)** по схеме **5-fold `StratifiedGroupKFold`** по группам историй (`train_groups.csv`, без утечек между историями).
   - Для расширения покрытия пересказов одной и той же новости в других сообществах выполняется **поиск ближайших соседей по всему корпусу `BAAI/bge-m3`** (`cos >= 0.72`, `date <= asked_at`) вокруг топ-4 процитированных LLM и топ-2 CE постов.
   - Ансамбль **`0.55 * LGBMClassifier + 0.45 * LGBMRanker (LambdaRank NDCG@5)`** по 36 признакам (скоры кросс-энкодера, гибридного поиска, голоса и ранги цитирования LLM, близость и временна́я дистанция до цитат/репостов, временны́е признаки `earliest`/`latest`, наличие ответа в тексте поста, формат вопроса).

---

## 2. Используемые предобученные модели (Open-Weights)

Все модели находятся в открытом доступе на HuggingFace Hub, автоматически скачиваются при первом запуске и работают полностью офлайн при наличии локального кэша (`HF_HUB_OFFLINE=1`). Внешние API и закрытые сервисы **не используются**.

| Этап | Модель (HuggingFace Repo ID) | Тип / Квантизация | Назначение | Лицензия |
|---|---|---|---|---|
| Stage 1 | `Qwen/Qwen2.5-7B-Instruct-AWQ` | LLM 7B (AWQ 4-bit) | Query Expansion & Decomposition | Apache 2.0 |
| Stage 2 & 4 | `BAAI/bge-m3` | Dense Bi-Encoder (FP16) | Индексация корпуса (142K) + поиск репостов | MIT |
| Stage 2 | `BAAI/bge-reranker-v2-m3` | Cross-Encoder (FP16) | Переранжирование кандидатов и подзапросов | Apache 2.0 |
| Stage 3A & 3B | `Qwen/Qwen3-8B-AWQ` | LLM 8B (AWQ 4-bit) | Основной ридер + аудитор статусов | Apache 2.0 |
| Stage 4 | `LightGBM` (обучается в ноутбуке) | Classifier + LambdaRank (5-fold) | Оптимизация топ-5 доказательств (AP@5) | MIT |

---

## 3. Требования к железу и времени запуска

- **GPU**: 1× NVIDIA T4 16 GB VRAM (или выше — L4 / A10 / A100 / RTX 3090).
- **RAM**: ≥ 12 GB (пиковое потребление ~5–6 GB RAM и ~13.5 GB VRAM).
- **Диск**: ~25 GB свободного места (кэш моделей HuggingFace + `dense_bge_m3.npy`).
- **Время полного запуска с нуля на 1× NVIDIA T4 16 GB** (индексация всех 142 226 постов + все 1 200 вопросов `train + test` + обучение LightGBM):
  - Stage 1 (Query Expansion): ~8 мин
  - Stage 2 (BM25 + `bge-m3` + `bge-reranker-v2-m3`): ~1 ч 10 мин
  - Stage 3A (`Qwen/Qwen3-8B-AWQ`): ~1 ч 05 мин
  - Stage 3B (Status Verifier, ~50 вопросов): ~3 мин
  - Stage 4 (5-fold LightGBM Classifier + LambdaRank + валидация): ~1.5 мин
  - **Итого**: **~2 ч 30 мин** (укладывается в лимит **≤ 6 часов на 1× T4 16 GB** с более чем 2× запасом).
- Все этапы поддерживают чекпоинтинг и автоматическое продолжение при перезапуске.

---

## 4. Инструкция по запуску

### Шаг 1. Подготовка данных
Поместите официальные файлы задачи в папку `./data` (или задайте путь через переменную окружения `NTO_DATA_DIR`):
```text
data/
├── corpus.parquet
├── train.csv
├── test.csv
├── train_groups.csv
├── score.py
├── submission.py
└── units.py
```

### Шаг 2. Установка зависимостей
```bash
pip install -r requirements.txt
```

### Шаг 3. Запуск через Jupyter Notebook (рекомендуется)
Откройте `solution.ipynb` (локально или в Google Colab с GPU T4), при необходимости укажите `DATA_DIR` в ячейке 0 и выполните **Run All**.

Итоговый валидированный файл предсказаний будет сохранён в `./submission.csv` (а также в `./work/sub_final_v2.csv`) и автоматически проверен официальным `submission.py`.

### Альтернатива: запуск из командной строки
```bash
export NTO_DATA_DIR=./data
export NTO_WORK_DIR=./work

python3 src/stage1_expand_vllm.py
python3 src/stage2_index_retrieve_rerank.py
python3 src/stage3_reader_vllm.py --model Qwen/Qwen3-8B-AWQ --tag qwen3_8b_v2 --max-posts 8 --max-chars 800 --max-model-len 6144 --max-tokens 480
python3 src/stage3_status_verify_vllm.py --in-preds $NTO_WORK_DIR/preds_qwen3_8b_v2.jsonl --out-preds $NTO_WORK_DIR/preds_qwen3_8b_verified.jsonl --model Qwen/Qwen3-8B-AWQ
python3 src/stage4_optimize.py --preds $NTO_WORK_DIR/preds_qwen3_8b_verified.jsonl --out-prefix final_v2
```

---

## 5. Результаты валидации (5-fold `StratifiedGroupKFold` OOF, `train.csv` = 800 вопросов)

Оценка официальным скриптом `score.py` (0 `invalid`, 0 `skip`):

| Конфигурация | Общий **S** | `light` | `medium` | `heavy` | `mean a` | `mean e` (AP@5) | Верных ответов |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 3A (`Qwen3-8B` без Stage 4) | 49.26 | 83.70 | 52.23 | 31.73 | 0.59 | 0.62 | 587 / 800 |
| + Stage 4 (4-fold `LGBMClassifier` + репосты) | 52.76 | 85.81 | 57.15 | 34.88 | 0.60 | 0.73 | 592 / 800 |
| **Итог: + Stage 3B (`StatusVerify`) + 5-fold `Classifier + LambdaRank`** | **54.01** | **85.94** | **58.51** | **36.55** | **0.61** | **0.74** | **596 / 800** |

Валидация итогового `submission.csv` официальным `submission.py --questions test.csv --corpus corpus.parquet`: **Valid submission: 400 rows (exit code 0)**.
