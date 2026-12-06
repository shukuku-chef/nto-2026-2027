"""Package train-only features, frozen weights and the source for fresh questions."""
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import zipfile
import pandas as pd

root=Path(__file__).resolve().parent
base=root.parent
ref=base.parent
dest=root/'deploy'
target=dest/'2b-full.zip'
tmp=target.with_suffix('.tmp')
train=set(pd.read_csv(root/'data/train.csv',dtype=str).qid)
cloud=ref/'cloud-kaggle/2b'
with tempfile.TemporaryDirectory(dir=dest) as directory:
    build=Path(directory)
    def put(src,name):
        output=build/name
        output.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,output)
    for n in ('adapt','hybrid','gpu_index','dense','cross','arithmetic','evidence_mix','late_features','late_rank'):
        put(base/(n+'.py'),'code/base/'+n+'.py')
    for n in ('onnx_difference','dense_inference','timeline','clauses','quantities','grounded_numbers','number_words',
              'expression_rank','passage_index','program_rank','compare','support','proof_pairs','proof_reader','choice_reader','choose_rank','fewshot','four_stack','value_features','make_judge_inputs','archive_language','evidence_rank'):
        put(root/(n+'.py'),'code/overnight/'+n+'.py')
    put(root/'kaggle/judge/train_judge.py','code/overnight/train_judge.py')
    for p in (root/'kaggle/judge-output/judge-adapter').glob('adapter*'):put(p,'models/judge-adapter/'+p.name)
    put(root/'predict_full.py','predict.py')
    put(root/'runtime.json','runtime.json')
    put(base/'weights/sentencepiece.bpe.model','models/sentencepiece.bpe.model')
    put(root/'deploy/components/e5.onnx.diff','models/e5.onnx.diff')
    for n in ['dense-tuned-ranker.joblib',*[f'dense-query-epoch{k}.safetensors' for k in (3,5,7)]]:
        put(cloud/n,'models/retriever/'+n)
    for p in (root/'kaggle/output/dense-adapter-4').iterdir():put(p,'models/dense-adapter-4/'+p.name)
    for p in [cloud/'cross-tuned.safetensors',root/'proof-epoch-2.safetensors',root/'proof-epoch-3.safetensors']:
        put(p,'models/'+p.name)
    for folder,names in [(base,['hybrid','arithmetic','arithmetic-dense','late']),
           (base/'colab',['hybrid']), (cloud,['hybrid','dense-tuned','cross']),
           (root,['grounded','grounded-support','witness','program','quantities','proof-reader',
                  'timeline','clauses','option-reader','fewshot','adapt','expression','judge'])]:
        for n in names:
            p=folder/(n+'-oof.csv')
            frame=pd.read_csv(p,dtype=str,keep_default_na=False)
            assert frame.qid.is_unique and set(frame.qid)==train
            put(p,'training/reference/'+str(p.relative_to(ref)))
    d=build/'training-json'
    d.mkdir()
    for name in ('grounded-ranks.json','witness-ranks.json'):
        data=json.loads((root/name).read_text())
        (d/name).write_text(json.dumps({k:v for k,v in data.items() if k in train}))
    for name in ('hybrid-choices.jsonl','fewshot.jsonl'):
        records=[r for r in map(json.loads,(root/name).read_text().splitlines()) if r['qid'] in train]
        assert len(records)==len(train)
        if name=='fewshot.jsonl':
            records=[{k:r[k] for k in ('qid','answer','evidence','fold')} for r in records]
        (d/name).write_text(''.join(json.dumps(r)+'\n' for r in records))
    (build/'README.md').write_text('''# 2Б. Qwen 2B с выбором ответа

```bash
python predict.py questions.csv result.csv --data /path/to/official/data
```

Поиск заново индексирует корпус. Затем модель читает найденные посты и сравнивает ответ с датами и числами из текстов. В папке training сохранены только внефолдовые признаки train. Для новых qid все ответы вычисляются заново.

Нужны CUDA, PyTorch, Transformers, PEFT, bitsandbytes, CatBoost, ONNX, ONNX Runtime, SentencePiece, scikit-learn, SciPy, NumPy, pandas, PyArrow, Joblib и safetensors. Версии локальной проверки в runtime.json. Основные веса E5 одновременно используются для восстановления исходной INT8-модели. Контрольная сумма её файла проверена после обратного преобразования.

С ключами --judge --language --rank-docs внефолдовая оценка 44,39. Сочетание --language --judge добавляет текстовый классификатор (44,08). Флаг --judge включает дообученную модель выбора ответа (43,68). Обычный запуск соответствует эксперименту two-pairs-trained-support (40,64). Флаг --expressions добавляет оценку вариантов вычислений из отдельных фраз (40,83). Файл с вопросами имеет официальный формат test.csv. Официальные данные передаются отдельно.
''')
    shutil.copyfile(base/'weights-transfer/reader-offline.zip',tmp)
    with zipfile.ZipFile(tmp,'a',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(build.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(build))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
assert tmp.stat().st_size<=2_000_000_000,tmp.stat().st_size
tmp.replace(target)
with target.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
info=dict(archive=target.name,sha256=sha,bytes=target.stat().st_size,training_qids=len(train),test_predictions_in_archive=0)
(dest/'full-package.json').write_text(json.dumps(info,indent=2)+'\n')
print(info,flush=True)
