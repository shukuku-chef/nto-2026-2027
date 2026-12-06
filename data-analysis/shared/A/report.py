import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

def publish(task, sample, pred, metric, folds, methods, description, chosen):
    folder = ROOT / 'work' / 'A' / str(task)
    out = ROOT / 'outbox' / f'A_{task}_v1.csv'
    assert len(pred) == len(sample) and np.isfinite(pred).all() and sample.iloc[:,0].is_unique
    sample = sample.copy()
    sample[sample.columns[1]] = pred
    sample.to_csv(out, index=False)
    score = {name: [float(v) for v in vals] for name,vals in methods.items()}
    meta = dict(task=task,version='v1',rows=len(pred),columns=list(sample),method=chosen,metric=metric,validation=folds,fold_scores=score,cv_mean=float(np.mean(score[chosen])),sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    if not (folder/'README.md').exists():
        (folder/'README.md').write_text(f'# Задача {task}\n\nИз корня NTO-2026 выполните `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python work/A/{task}/solve.py`. Нужны Python, pandas, numpy, scipy и scikit-learn. Данные читаются из data/{task}. Результаты находятся в outbox/A_{task}_v1.csv и одноимённом JSON.\n\n{description}\n')
    table = '\n'.join(f"| {name} | {', '.join(f'{v:.6f}' for v in vals)} | {np.mean(vals):.6f} |" for name,vals in score.items())
    (folder/'EXPERIMENTS.md').write_text(f'# Локальная проверка\n\n{folds}. Метрика {metric}. В таблице приведено арифметическое среднее оценок на фолдах.\n\n| Метод | По фолдам | Среднее |\n|---|---|---:|\n{table}\n\nВыбран метод «{chosen}» по средней оценке на указанных фолдах. Итоговый прогноз использует всю доступную историю. Скрытый тест не оценивался.\n')
    print(task, chosen, meta['cv_mean'],flush=True)

def publish_v2(task,sample,pred,metric,scores,selected,explanation,version='v2',script='improve.py'):
    base=ROOT/'outbox'/f'A_{task}_v1.csv'
    if not base.exists() or not base.with_suffix('.json').exists():
        import subprocess
        import sys
        subprocess.run([sys.executable,str(ROOT/'work'/'A'/str(task)/'solve.py')],check=True)
    out=base.with_name(f'A_{task}_{version}.csv')
    old=pd.read_csv(base)
    frame=sample.copy()
    frame[frame.columns[1]]=pred
    assert frame.iloc[:,0].equals(old.iloc[:,0]) and np.isfinite(pred).all()
    frame.to_csv(out,index=False)
    delta=abs(frame.iloc[:,1]-old.iloc[:,1])
    info=json.loads(base.with_suffix('.json').read_text())
    info.update(version=version,method=selected,fold_scores=scores,cv_mean=float(np.mean(scores[selected])),cv_gain=float(np.mean(scores['v1'])-np.mean(scores[selected])),changed=int((delta>1e-8).sum()),mean_absolute_change=float(delta.mean()),max_absolute_change=float(delta.max()),sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    folder=ROOT/'work'/'A'/str(task)
    table='\n'.join(f"| {k} | {', '.join(f'{v:.6f}' for v in x)} | {np.mean(x):.6f} |" for k,x in scores.items())
    (folder/f'EXPERIMENTS_{version}.md').write_text(f'# Сравнение версии {version}\n\n{info["validation"]}. {metric}.\n\n| Метод | По фолдам | Среднее |\n|---|---|---:|\n{table}\n\nВыбран {selected}. {explanation}\n\nИзменено {info["changed"]} из {len(frame)} прогнозов. Среднее абсолютное изменение {delta.mean():.2f}, максимальное {delta.max():.2f}. Для воспроизведения из корня проекта выполните `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python work/A/{task}/{script}`.\n')
