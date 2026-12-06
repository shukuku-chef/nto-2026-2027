# 05. Фальшивые отзывы

Лучший результат Datanto **72,71**, 2026-11-30 23:36 МСК. Локальная проверка для этой версии — ROC-AUC 0,81837 на прокси-разметке. [Зачтённый CSV](submissions/2026-11-30-datanto-72.71-C_5_v2.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/C/predict_saved.py 5 data/5/test.csv /tmp/nto-ad-05.csv
python validate.py 5 /tmp/nto-ad-05.csv
```

## Локальные кандидаты

- ROC-AUC 0,818927 на основных фолдах. Сравнение использует прокси-разметку. [CSV](submissions/2026-12-01-local-crossed-irt.csv)

## Журнал работы

## Обновление раунда `goal850` (3–4 декабря)

Результат улучшен с 72,71 до **72,77** ([`2026-12-03-datanto-72.77-task_05_semisupervised.csv`](submissions/2026-12-03-datanto-72.77-task_05_semisupervised.csv), скрипт [`../goal850/src/fake_semisupervised.py`](../goal850/src/fake_semisupervised.py)).

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
