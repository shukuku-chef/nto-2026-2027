from pathlib import Path
import hashlib
import json
import shutil
import zipfile

root=Path(__file__).resolve().parent
base=root.parent
cloud=base.parent/'cloud-kaggle/2b'
folder=root/'deploy'
folder.mkdir(exist_ok=True)
target=folder/'2b-trained-reader.zip'
tmp=target.with_suffix('.tmp')
model_files=[(p,'overnight/models/dense-adapter-4/'+p.name) for p in (root/'kaggle/output/dense-adapter-4').iterdir()]
model_files += [(cloud/name,'overnight/models/retriever/'+name) for name in
                ['dense-query-epoch3.safetensors','dense-query-epoch5.safetensors','dense-query-epoch7.safetensors',
                 'dense-tuned-ranker.joblib']]
scripts=[(base/(k+'.py'),k+'.py') for k in ['adapt','hybrid','gpu_index']]
scripts += [(root/f,'overnight/'+f) for f in ('predict_adapt.py','dense_inference.py','runtime.json')]
readme='''# 2Б. Дообученная Qwen 2B

Из папки с распакованным архивом:

```bash
python overnight/predict_adapt.py questions.csv result.csv --data /path/to/official/data
```

Нужны CUDA, PyTorch, Transformers с Qwen3.5, PEFT, bitsandbytes, scikit-learn, pyarrow, pandas, NumPy, joblib и safetensors. Код заново строит индекс по корпусу. На test ему нужны колонки qid, question, asked_at, answer_format, unit, options. Обучающая выборка и программы проверки читаются из официальной папки data.

Здесь один дообученный читатель. Его локальная оценка на четырёх обучающих фолдах 36,59. Оценки ансамбля относятся к отдельному решению.
'''
small=root/'kaggle/deploy-input'
small.mkdir(exist_ok=True)
shutil.copyfile(root/'kaggle/benchmark_direct.py',small/'benchmark_direct.py')
with zipfile.ZipFile(small/'trained-components.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for source,name in model_files+scripts:z.write(source,'standalone/'+name)
    z.writestr('standalone/README.md',readme)
(small/'dataset-metadata.json').write_text(json.dumps({'id':'shukuku/nto-private-standalone-components','title':'NTO private standalone components','licenses':[{'name':'other'}]}))
shutil.copyfile(base/'weights-transfer/reader-offline.zip',tmp)
with zipfile.ZipFile(tmp,'a',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for source,name in model_files+scripts:z.write(source,name)
    z.writestr('README.md',readme)
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
assert tmp.stat().st_size<=2_000_000_000,tmp.stat().st_size
tmp.replace(target)
with target.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
info={'archive':target.name,'size':target.stat().st_size,'sha256':sha,'contains_official_data':False}
(folder/'trained-package.json').write_text(json.dumps(info,indent=2)+'\n')
print(info,flush=True)
