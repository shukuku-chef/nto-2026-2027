"""Evaluate completed runs and keep the latest full comparison on disk."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import pandas as pd
from compare import read

here=Path(__file__).resolve().parent
def run(args):
    with (here/'evaluation.log').open('a') as log:
        proc=subprocess.run([sys.executable,*args],cwd=here,stdout=log,stderr=subprocess.STDOUT)
        proc.check_returncode()
def finish(stage):
    run(['finalize.py'])
    run(['data/submission.py','current-best.csv','--questions','data/test.csv','--corpus','data/corpus.parquet'])
    report=json.loads((here/'current-best.json').read_text())
    for name in ['current-best.csv','current-best-oof.csv','current-best.json']:
        (here/name.replace('current-best',stage)).write_bytes((here/name).read_bytes())
    with (here.parent.parent/'EXPERIMENTS.md').open('a') as f:
        scores=', '.join(f'{name} {s:.4f}' for name,s in report['candidates'].items())
        selection=', '.join(f'{fmt} = {name}' for fmt,name in report['selected'].items())
        f.write(f"\n{datetime.now():%d.%m %H:%M}, 2Б. {stage}. Сравнение на одинаковой выдаче, "
                f"800 OOF-вопросов в 382 историях. {scores}. Выбор метода на других историях "
                f"дал {report['CV']:.4f}. Для теста: {selection}. Файл 2b/overnight/{stage}.csv "
                f"прошёл строгую локальную проверку на 400 вопросах. LB не измерялся.\n")
    print(stage,report['CV'],flush=True)
def ready(stem):
    return all((here/(stem+s+'.csv')).exists() for s in ('-oof',''))
while not ready('option-reader'): time.sleep(20)
run(['select_answers.py','blend'])
finish('options-final')
while not ready('fewshot'): time.sleep(30)
run(['select_answers.py','fewshot-blend','--readers','fewshot'])
finish('fewshot-final')
output=here/'kaggle/output'
while not all((output/f'dense-adapt-{k}.csv').exists() for k in range(5)): time.sleep(45)
train=read(here/'data/train.csv')
test=read(here/'data/test.csv')
oof=pd.concat([read(output/f'dense-adapt-{k}.csv') for k in range(4)])
assert oof.index.is_unique and set(oof.index)==set(train.index)
oof.loc[train.index].to_csv(here/'adapt-oof.csv')
pred=read(output/'dense-adapt-4.csv')
assert pred.index.is_unique and set(pred.index)==set(test.index)
pred.loc[test.index].to_csv(here/'adapt.csv')
run(['select_answers.py','adapt-blend','--readers','fewshot','adapt'])
finish('overnight-final')
