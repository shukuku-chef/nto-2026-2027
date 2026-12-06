from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def inputs(task):
    folder = ROOT / "data" / str(task)
    return [pd.read_csv(folder / name) for name in ["train.csv", "test.csv", "sample_submission.csv"]]

def finish(task, sample, test, pred, metric, scores, model, design, version="v1"):
    target = sample.columns[-1]
    assert test.id.is_unique and sample.id.is_unique and set(test.id) == set(sample.id)
    sample[target] = pd.Series(pred, index=test.id).reindex(sample.id).to_numpy()
    assert np.isfinite(sample[target]).all()
    path = ROOT / 'outbox' / f'C_{task}_{version}.csv'
    sample.to_csv(path, index=False)
    meta = dict(task=task, version=version, file=path.name, rows=len(sample), metric=metric,
                model=model, cv=float(np.mean(scores[model])), fold_scores=scores, validation=design,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    lines = [f'# Задача {task}. Эксперименты', '', design, '', '| Модель | Оценки по фолдам | Среднее |', '|---|---|---:|']
    for name, values in scores.items():
        lines.append(f"| {name} | {', '.join(f'{v:.5f}' for v in values)} | {np.mean(values):.5f} |")
    lines += ['', f'Итоговая модель — {model}. Метрика — {metric}. Скрытый тест здесь не оценивался.']
    (ROOT/'work'/'C'/str(task)/('EXPERIMENTS.md' if version == 'v1' else f'EXPERIMENTS_{version}.md')).write_text('\n'.join(lines)+'\n')
    print(meta, flush=True)
