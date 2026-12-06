"""Bundle an offline text-only reader and dated passages for CPU notebooks."""
from pathlib import Path
import hashlib
import json
import re
import zipfile
import requests
import pandas as pd
from compare import read

root=Path(__file__).resolve().parent
folder=root/'kaggle'/'gemma-input'
repo='bartowski/google_gemma-3-4b-it-GGUF'
revision='71506238f970075ca85125cd749c28b1b0eee84e'
name='google_gemma-3-4b-it-IQ3_XS.gguf'
model=folder/name
listing=requests.get(f'https://huggingface.co/api/models/{repo}/tree/{revision}',timeout=30)
listing.raise_for_status()
item=next(r for r in listing.json() if r['path']==name)
def hashfile(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if not model.exists():
    tmp=folder/(name+'.part')
    url=f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
    with requests.get(url,stream=True,timeout=120) as resp,tmp.open('wb') as f:
        resp.raise_for_status()
        for data in resp.iter_content(2**20):f.write(data)
    assert tmp.stat().st_size==item['size'] and hashfile(tmp)==item['lfs']['oid']
    tmp.replace(model)
assert hashfile(model)==item['lfs']['oid']
info=dict(model=repo,revision=revision,name=name,sha256=item['lfs']['oid'],bytes=model.stat().st_size)
(root/'kaggle/gemma-weights.json').write_text(json.dumps(info,indent=2)+'\n')
cor=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
hints=json.loads((root/'strict-hints.json').read_text())
q=pd.concat([read(root/'data'/f'{p}.csv') for p in ('train','test')])
retr=pd.concat([read(root/f'strict-symbolic{s}.csv') for s in ('-oof','')]).loc[q.index]
forms={'choice':'a, b, c или d','status':'done (статус выполнено), promised (обещание), postponed (перенос), cancelled (отмена)',
       'number':'число без единиц','date':'дату YYYY-MM-DD','yesno':'yes или no'}
def terms(t):return {w[:5] for w in re.findall(r'\w{3,}',t.lower())}
rows=[]
for i,row in enumerate(q.itertuples()):
    ids=retr.evidence.iat[i].split()
    docs=[]
    query=terms(row.question+' '+row.options)
    for k,j in enumerate(ids,1):
        d=cor.loc[int(j)]
        assert str(d.date)<=row.asked_at
        parts=re.split(r'(?<=[.!?])\s+|\n+',d.text)
        select=sorted(range(len(parts)),key=lambda n:-len(terms(parts[n])&query))[:3]
        context=' '.join(parts[n] for n in sorted(select))[:680]
        docs.append(f'[{k}] {d.date}. {context}')
    choices=hints.get(row.Index,[])
    hint='\nВарианты расчёта: '+', '.join(choices)+'. Можно дать другой ответ.' if choices else ''
    prompt=row.question+'\n'+row.options+'\n\n'+'\n\n'.join(docs)+'\n\nНа дату '+row.asked_at+'. '+row.question+hint+'\nОтвет: '+forms[row.answer_format]+'. '+row.unit+'. Если есть только намерение, допустим promised, если нет сведений, no_info. Сначала укажи короткую опорную фразу, затем ответ и номера подтверждающих постов.'
    rows.append(dict(qid=row.Index,prompt=prompt,ids=ids,fmt=row.answer_format,fallback=retr.answer.iat[i]))
lib=Path('/usr/local/lib/ollama')
files=['llama-server','libllama-server-impl.so','libllama-common.so.0','libmtmd.so.0','libllama.so.0','libggml.so.0',
       'libggml-base.so.0','libgomp.so.1',*[p.name for p in lib.glob('libggml-cpu-*.so')],
       *[p.name for p in lib.glob('*LICENSE*')]]
with zipfile.ZipFile(folder/'cpu-reader.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(lib/f,'cpu/'+f)
    z.writestr('gemma-questions.json',json.dumps(rows,ensure_ascii=False))
    z.writestr('gemma-weights.json',json.dumps(info))
    z.write(root/'data/submission.py','submission.py')
    z.write(root/'local_gguf.py','local_gguf.py')
print('verified model and rows',info['bytes'],len(rows),flush=True)
