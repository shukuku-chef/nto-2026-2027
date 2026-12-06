"""Extend the archived paired verifier with two source-intervention steps."""
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
source = root / 'one-t4-paired-stack.zip'
dest = root / 'one-t4-context-odds.zip'
pending = dest.with_suffix('.tmp')
readme = ('Окружение Python 3.13.16, зависимости в requirements.txt, одна NVIDIA T4 и 12 GB RAM. '
          'Поместите train.csv, test.csv и sample_submission.csv организаторов в 2a/data. '
          'Выполните python reproduce.py 2a. Результат — context-odds.csv в каталоге запуска. '
          'Время полного последовательного обучения этой версии не измерено.\n')
with ZipFile(source) as baseline, ZipFile(pending,'w',ZIP_DEFLATED) as out:
    config = json.loads(baseline.read('selected.json'))
    recipe = config['2a']
    env = dict(recipe['steps'][-1]['env'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for command in [
        ['intervention_scores.py'],
        ['context_odds.py','paired-stack','--features','modern-interventions.npy',
         '--original','modern-probs.npz','--output','context-odds']
    ]:
        recipe['steps'].append({'engine':'kaggle', 'args':command, 'env':env})
        recipe['code'].append(command[0])
    recipe['csv'] = 'context-odds.csv'
    for item in baseline.infolist():
        if item.filename in {'selected.json','RUN.txt'}:
            continue
        with baseline.open(item) as original, out.open(item,'w') as target:
            shutil.copyfileobj(original,target,1024*1024)
    interventions = (root.parent/'intervention_scores.py').read_text()
    out.writestr('2a/intervention_scores.py',interventions.replace('from modern_verify import','from modern_shared import'))
    out.write(root/'context_odds.py','2a/context_odds.py')
    out.writestr('selected.json',json.dumps(config,indent=2))
    out.writestr('RUN.txt',readme)
with ZipFile(pending) as check:
    assert check.testzip() is None and pending.stat().st_size < 200_000_000
    assert all('2a/'+name in check.namelist() for name in recipe['code'])
pending.replace(dest)
print(dest.stat().st_size)
