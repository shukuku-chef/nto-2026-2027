# 01. Солнечные панели

Лучший результат Datanto **93,70**, 2026-11-30 20:31 МСК. Локальная проверка для этой версии — MAE 0,10749. [Зачтённый CSV](submissions/2026-11-30-datanto-93.70-A_1_v1.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/A/1/solve.py
python validate.py 1 outbox/A_1_v1.csv
```

## Локальные кандидаты

- MAE 0,104905 [CSV](submissions/2026-11-30-local-A-1-v3.csv)

## Журнал работы

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
