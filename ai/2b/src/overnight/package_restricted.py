"""Write the text-only NF4 reader, archive encoder and training-only features."""
from pathlib import Path
import hashlib
import os
import json
import zipfile
import pandas as pd
from restricted_reader import adapt_weights

root=Path(__file__).resolve().parent
base=root.parent
cloud=base.parent/'cloud-kaggle/2b'
b=root/'nf4-compact'
models=b/'model'
reader_tables=Path(os.environ.get('NTO_READER_TABLES',root))
assert (models/'model.safetensors.index.json').exists()
target=root/'deploy/2b-archive-nf4.zip'
tmp=target.with_suffix('.tmp')
train=set(pd.read_csv(root/'data/train.csv').qid)
adapt_weights(root/'kaggle/four-output/four-adapter-4',b/'adapter-4')
core='gpu_index hybrid cross dense dense_tune arithmetic evidence_mix late_features late_rank'
pipeline='onnx_difference checkpoint_difference dense_inference timeline clauses quantities grounded_numbers number_words program_rank compare support adapt4_data compact_embedding sparse_encoder vocabulary restricted_reader restricted_answers four_stack value_features evidence_rank proof_pairs proof_reader explanations'
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for folder,scripts in [(base,core),(root,pipeline)]:
        for name in scripts.split():
            z.write(folder/(name+'.py'),'code/'+('base' if folder==base else 'overnight')+'/'+name+'.py')
    z.write(root/'predict_full.py','predict.py')
    for f in (base/'e5-fp16').iterdir():
        if f.name!='model.safetensors':z.write(f,'e5-fp16/'+f.name)
    files={
        'models/e5-sparse.safetensors':b/'e5-sparse.safetensors',
        'models/e5.onnx.diff':root/'deploy/components/e5.onnx.diff',
        'models/cross-tuned.safetensors.npz':root/'deploy/components/cross-tuned.safetensors.npz',
        'models/retriever/dense-tuned-ranker.joblib':cloud/'dense-tuned-ranker.joblib',
        'models/sentencepiece.bpe.model':base/'weights/sentencepiece.bpe.model',
        'restricted/vocabulary.json':b/'vocabulary.json',
        'restricted/embedding.npz':b/'embedding.npz',
        'source.json':b/'source.json',
        'runtime.json':root/'runtime.json',
    }
    for n,p in files.items():z.write(p,n)
    for f in (b/'adapter-4').iterdir():z.write(f,'restricted/adapter/'+f.name)
    for f in (b/'tokenizer').iterdir():z.write(f,'restricted/tokenizer/'+f.name)
    for f in sorted(models.iterdir()):
        if f.name!='part-1-0000.safetensors':z.write(f,'restricted/model/'+f.name)
    for folder,names in [(base,'hybrid arithmetic arithmetic-dense late'),(base/'colab','hybrid'),(cloud,'hybrid dense-tuned cross'),
                         (root,'grounded grounded-support witness program quantities timeline clauses proof-reader restricted4')]:
        for n in names.split():
            p=folder/(n+'-oof.csv')
            archive_path='training/reference/'+str(p.relative_to(base.parent))
            if n=='restricted4':p=reader_tables/p.name
            q=pd.read_csv(p,dtype=str)
            assert q.qid.is_unique and set(q.qid)==train
            z.write(p,archive_path)
    for n in ['grounded-ranks.json','witness-ranks.json']:
        table=json.loads((root/n).read_text())
        z.writestr('training-json/'+n,json.dumps({i:row for i,row in table.items() if i in train}))
    confidence=json.loads((reader_tables/'restricted4-confidence.json').read_text())
    z.writestr('training-confidence/restricted4.json',json.dumps({i:confidence[i] for i in sorted(train)}))
    extra=[root/f'deploy/components/dense-query-epoch{k}.safetensors.npz' for k in (3,5,7)]
    included=z.fp.tell()+sum(f.stat().st_size for f in extra)+500000<=2_000_000_000
    if included:
        for f in extra:z.write(f,'models/retriever/'+f.name)
    extra_proof=[root/f'deploy/components/proof-epoch-{k}.safetensors.npz' for k in (2,3)]
    included_proof=z.fp.tell()+sum(f.stat().st_size for f in extra_proof)+500000<=2_000_000_000
    if included_proof:
        for f in extra_proof:z.write(f,'models/'+f.name)
    manifest={}
    for f in [b/'vocabulary.json',b/'embedding.npz',b/'e5-sparse.safetensors',
              b/'adapter-4/adapter_model.safetensors',root/'kaggle/four-output/four-adapter-4/adapter_model.safetensors']:
        with f.open('rb') as stream:manifest[str(f.relative_to(root))]=hashlib.file_digest(stream,'sha256').hexdigest()
    z.writestr('component-sha256.json',json.dumps(manifest,indent=2))
    z.writestr('README.md','''# 2Б. Ответы по архиву

```bash
python predict.py questions.csv result.csv --data /path/to/official/data
```

Qwen 4B читает найденные посты и выдаёт ответ с номерами источников. В модели сохранены текстовые слои в NF4. Русский словарь построен по корпусу и train. Редкие токены раскладываются на исходные части BPE. Строки эмбеддингов E5 отобраны тем же способом по встречаемости. Все входные вопросы рассчитываются заново.

Флаг --rank-docs дополнительно сравнивает предложенный моделью ответ с вычислениями по постам и ранжирует подтверждающие посты.

Для запуска нужны CUDA, PyTorch, Transformers, PEFT, bitsandbytes, CatBoost, ONNX Runtime, ONNX, SentencePiece, NumPy, pandas, PyArrow, scikit-learn, SciPy, Joblib и safetensors. Код работает офлайн.
''')
size=tmp.stat().st_size
assert size<=2_000_000_000,size
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
tmp.replace(target)
with target.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
info=dict(archive=target.name,bytes=size,sha256=sha,query_snapshots_included=included,proof_snapshots_included=included_proof,training_qids=len(train),test_predictions_in_archive=0)
(root/'deploy/restricted-package.json').write_text(json.dumps(info,indent=2)+'\n')
print(info)
