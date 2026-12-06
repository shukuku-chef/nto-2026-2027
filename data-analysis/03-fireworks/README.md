# 03. Салют

Лучший результат Datanto **98,50**, 2026-11-30 21:34 МСК. Локальная проверка для этой версии — Accuracy 239/240. [Зачтённый CSV](submissions/2026-11-30-datanto-98.50-A_3_v1.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/A/fitted_predict.py 3 data/3/test.csv /tmp/nto-ad-03.csv
python validate.py 3 /tmp/nto-ad-03.csv
```

## Журнал работы

## Обновление раунда `goal850` (3–4 декабря)

Результат улучшен с 98,50 до **98,64** ([`2026-12-03-datanto-98.64-task_03_equal_shells.csv`](submissions/2026-12-03-datanto-98.64-task_03_equal_shells.csv), скрипт [`../goal850/src/shells.py`](../goal850/src/shells.py)).

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
