"""Preserve the highest-scoring validated family in the local working directory."""
from datetime import datetime
from best_result import save_best
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from compare import read

here=Path(__file__).resolve().parent
family,stage=sys.argv[1:]
stem='family-'+family
def run(script,*args,log):
    subprocess.run([sys.executable,script,*args],cwd=here,stdout=log,stderr=subprocess.STDOUT,check=True)
with (here/(stage+'.log')).open('a') as log:
    run('family.py',family,log=log)
    run('data/submission.py',stem+'.csv','--questions','data/test.csv','--corpus','data/corpus.parquet',log=log)
report=json.loads((here/(stem+'.json')).read_text())
report['stage']=stage
paths=[here/(stem+s) for s in ('.csv','-oof.csv')]
for p in paths: shutil.copyfile(p,here/p.name.replace(stem,stage))
report['dependencies']={}
for source in set(report['answers'].values())|{report['evidence']}:
    parent=here.parent if source=='arithmetic-dense' else here
    report['dependencies'][source]={s:hashlib.sha256((parent/(source+s+'.csv')).read_bytes()).hexdigest() for s in ('','-oof')}
(here/(stage+'.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
save_best(report, *paths)
with (here.parent.parent/'EXPERIMENTS.md').open('a') as f:
    f.write(f"\n{datetime.now():%d.%m %H:%M}, 2Б. {stage}, OOF {report['CV']:.4f}, 800 вопросов. "
            f"Доказательства {report['evidence']}. Модели по формату: "
            +', '.join(k+' = '+v for k,v in sorted(report['answers'].items()))+
            ". Официальная проверка формата пройдена. Отправки нет.\n")
