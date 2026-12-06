# 08. Поддержка

Лучший результат Datanto **99,28**, 2026-11-30 21:41 МСК. Локальная проверка для этой версии — Accuracy 0,99225 с группировкой одинаковых входов. [Зачтённый CSV](submissions/2026-11-30-datanto-99.28-B_8_v1.csv)

[Условие](statement.md) · [Данные](data/) · [Код](src/)

## Воспроизведение

Код задачи находится в [`src/`](src/), исходные данные — в [`data/`](data/), сабмиты — в [`submissions/`](submissions/).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/B/8/predict.py data/8/test.csv /tmp/nto-ad-08.csv
python validate.py 8 /tmp/nto-ad-08.csv
```

Для запуска нужны PyTorch и Transformers. Локальный энкодер лежит в code/encoder.

## Журнал работы

См. также [общую таблицу результатов](../README.md) и [журнал `RESULTS.md`](../docs/RESULTS.md).
