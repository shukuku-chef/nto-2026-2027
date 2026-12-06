"""Pack the native four-billion reader with the data needed to rebuild its retrieval."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import pandas as pd

root=Path(__file__).resolve().parent
base=root.parent
cloud=base.parent/'cloud-kaggle/2b'
target=root/'deploy/2b-native-trained.zip'
tmp=target.with_suffix('.tmp')
train=set(pd.read_csv(root/'data/train.csv').qid)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
family={'base':'gpu_index hybrid cross dense dense_tune arithmetic evidence_mix late_features late_rank',
        'overnight':'onnx_difference checkpoint_difference dense_inference timeline clauses quantities grounded_numbers number_words program_rank compare support native_answers adapt4_data local_gguf'}
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for folder,scripts in family.items():
        for name in scripts.split():
            z.write((root if folder=='overnight' else base)/(name+'.py'),'code/'+folder+'/'+name+'.py')
    z.write(root/'predict_full.py','predict.py')
    for p in (base/'e5-fp16').glob('*'):
        if p.is_file():z.write(p,'e5-fp16/'+p.name)
    files={
        'native/model.gguf':root/'gguf/Qwen3.5-4B-UD-IQ2_M.gguf',
        'native/adapter.gguf':root/'gguf/adapt-4.gguf',
        'models/cross-tuned.safetensors.npz':root/'deploy/components/cross-tuned.safetensors.npz',
        'models/retriever/dense-tuned-ranker.joblib':cloud/'dense-tuned-ranker.joblib',
        'models/sentencepiece.bpe.model':base/'weights/sentencepiece.bpe.model',
        'models/e5.onnx.diff':root/'deploy/components/e5.onnx.diff',
        'runtime.json':root/'runtime.json',
        'weights.json':root/'gguf/weights.json',
    }
    for n,p in files.items():z.write(p,n)
    for folder,names in [(base,'hybrid arithmetic arithmetic-dense late'),(base/'colab','hybrid'),(cloud,'hybrid dense-tuned cross'),
                         (root,'grounded grounded-support witness program quantities timeline clauses')]:
        for n in names.split():
            p=folder/(n+'-oof.csv')
            q=pd.read_csv(p,dtype=str)
            assert q.qid.is_unique and set(q.qid)==train
            z.write(p,'training/reference/'+str(p.relative_to(base.parent)))
    for n in ['grounded-ranks.json','witness-ranks.json']:
        table=json.loads((root/n).read_text())
        z.writestr('training-json/'+n,json.dumps({i:row for i,row in table.items() if i in train}))
    z.writestr('README.md','''# 2Б. Дообученная Qwen 4B

```bash
python predict.py questions.csv result.csv --data /path/to/official/data --server /path/to/llama-server
```

Поиск заново индексирует корпус. Затем по обучающим вопросам восстанавливаются три версии энкодера запросов. Полнотекстовый поиск, обученный поиск и сверка по датам выбирают посты. Для числа и даты модель также получает варианты вычислений. Ответ и номера постов она генерирует сама.

Нужны совместимая сборка llama.cpp с поддержкой Qwen3.5, CUDA и Python-зависимости из runtime.json. На машине автора используется /usr/local/lib/ollama/llama-server. Перед запуском подготовьте библиотеки офлайн. В архиве сохранены только внефолдовые признаки train. Исходные данные берутся из указанного каталога. 
''')
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
size=tmp.stat().st_size
assert size<=2_000_000_000,size
tmp.replace(target)
info=dict(name=target.name,bytes=size,sha256=digest(target),training_rows=len(train),test_predictions_in_archive=0)
(root/'deploy/native-package.json').write_text(json.dumps(info,indent=2)+'\n')
print(info)
