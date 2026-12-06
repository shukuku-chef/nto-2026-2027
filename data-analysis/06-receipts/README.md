# 06. Чеки

Лучший результат Datanto **99,62**, 2026-11-30 20:33 МСК. Локальная проверка для этой версии — Accuracy 50/50. [Зачтённый CSV](submissions/2026-11-30-datanto-99.62-B_6_v2.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/B/6/predict.py data/6/test.csv /tmp/nto-ad-06.csv
python validate.py 6 /tmp/nto-ad-06.csv
```

## Журнал работы

## Обновление раунда `goal850` (3–4 декабря)

Результат улучшен с 99,62 до **99,68** ([`2026-12-03-datanto-99.68-task_06_balanced.csv`](submissions/2026-12-03-datanto-99.68-task_06_balanced.csv), скрипт [`../goal850/src/receipt_balance.py`](../goal850/src/receipt_balance.py)).

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
