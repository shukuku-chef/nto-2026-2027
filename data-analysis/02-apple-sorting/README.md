# 02. Новая линия

Лучший результат Datanto **65,95**, 2026-11-29 13:16 МСК. Локальная проверка для этой версии — ROC-AUC 0,80524 на групповой холодной проверке. [Зачтённый CSV](submissions/2026-11-29-datanto-65.95-task2_counts.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/B/2/predict.py counts data/2/test.csv /tmp/nto-ad-02.csv
python validate.py 2 /tmp/nto-ad-02.csv
```

## Локальные кандидаты

- ROC-AUC 0,80585 на той же холодной проверке. Поздние проверки показали чувствительность к режиму хранения. [CSV](submissions/2026-11-30-local-B-2-v2.csv)

## Журнал работы

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
