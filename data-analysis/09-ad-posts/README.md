# 09. Рекламный пост

Лучший результат Datanto **89,66**, 2026-12-01 22:53 МСК. Локальная проверка для этой версии — ROC-AUC 0,969805. [Зачтённый CSV](submissions/2026-12-01-datanto-89.66-C_9_v3.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/C/top2/run_selected.py --verify-only
python validate.py 9 work/C/top2/submission.csv
```

Команда сверяет прогноз модели с готовым CSV. Снимите `--verify-only`, чтобы переобучить модель.

## Журнал работы

## Обновление раунда `goal850` (3–4 декабря)

Результат улучшен с 89,66 до **91,80** ([`2026-12-04-datanto-91.80-task_09_full_answers_blend.csv`](submissions/2026-12-04-datanto-91.80-task_09_full_answers_blend.csv), скрипт [`../goal850/src/ad_four_blend.py`](../goal850/src/ad_four_blend.py)).

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
