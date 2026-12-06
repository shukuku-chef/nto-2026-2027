"""Point the local solution notebook at the archived run selected on grouped CV."""
from datetime import datetime
import json
from pathlib import Path
import shutil

root=Path(__file__).resolve().parent
result=root/'kaggle/portable-output'
report=json.loads((result/'portable-package.json').read_text())
run=json.loads((result/'portable-runtime.json').read_text()) if (result/'portable-runtime.json').exists() else {}
book=json.loads((root/'2B_архив.ipynb').read_text())
flags=report['flags']
for cell in book['cells']:
    s=''.join(cell['source']).replace('deploy/2b-archive-nf4.zip','deploy/2b-portable-final.zip')
    if cell['cell_type']=='markdown':
        s+=' Оценка по 800 вопросам train: '+f"{report['CV']:.2f}".replace('.',',')+'.'
    else:
        text=', '.join(json.dumps(f) for f in flags)
        s=s.replace('str(data), "--rank-docs",','str(data),'+(' '+text+',' if text else ''))
        compile(s,'2B_4B_итог.ipynb','exec')
    cell['source']=s.splitlines(keepends=True)
path=root/'2B_4B_итог.ipynb'
path.write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n')
best=json.loads((root/'best-local.json').read_text())
if best['stage']=='kaggle-'+report['candidate'] and run.get('rows')==400:
    old=root/'2B_final.ipynb'
    backup=root/'2B_44_39.ipynb'
    if old.exists() and not backup.exists():shutil.copy2(old,backup)
    shutil.copyfile(path,old)
with (root.parent.parent/'EXPERIMENTS.md').open('a') as f:
    f.write(f"\n{datetime.now():%d.%m %H:%M}, 2Б. Приватный Kaggle. {report['candidate']}, CV {report['CV']:.4f}, архив {report['bytes']} байт, SHA-256 {report['sha256']}. ")
    if run:f.write(f"Сырые 400 вопросов, одна T4, {run['seconds']:.1f} с, пик суммарного RSS {run['peak_rss_bytes']} байт, совпали ответы {run['same_answers']}/400. ")
    f.write("Отправок на OrangeHack не было.\n")
