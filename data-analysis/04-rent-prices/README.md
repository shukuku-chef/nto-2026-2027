# 04. Цена аренды

Лучший результат Datanto **85,95**, 2026-11-30 22:42 МСК. Локальная проверка для этой версии — MAPE 0,090215. [Зачтённый CSV](submissions/2026-11-30-datanto-85.95-A_4_v3.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/A/4/forecast_v3.py data/4/test.csv /tmp/nto-ad-04.csv
python validate.py 4 /tmp/nto-ad-04.csv
```

## Локальные кандидаты

- MAPE 0,090026 на основных отсечениях. На поздних окнах выигрыш не подтвердился. [CSV](submissions/2026-12-01-local-rent-repeats.csv)

## Журнал работы

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
