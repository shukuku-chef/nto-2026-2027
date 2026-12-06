"""Pack the standalone model, its two encoders and runtime-independent inference code."""
from pathlib import Path
import hashlib
import json
import zipfile

root=Path(__file__).resolve().parent
base=root.parent
folder=root/'deploy'
folder.mkdir(exist_ok=True)
target=folder/'2b-strict.zip'
tmp=target.with_suffix('.tmp')
scripts=['predict_archive','matched_retrieval','timeline','strict','strict_score','reader4',
         'quantities','number_words','compare','local_gguf']
files=[*(root/(n+'.py') for n in scripts),base/'dense.py',root/'index-cache.json',
       root/'runtime.json',root/'gguf'/'weights.json',root/'gguf'/'Qwen3.5-4B-UD-IQ2_M.gguf',
       base/'weights'/'model_qint8_avx512_vnni.onnx',base/'weights'/'sentencepiece.bpe.model']
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for p in files:
        z.write(p,p.relative_to(base).as_posix())
    z.writestr('README.md', '''# 2Б. Поиск и ответ на новые вопросы

Распакуйте архив. Папка с официальными данными передаётся параметром data. Рядом с Python нужны llama-server с поддержкой Qwen3.5, curl, CatBoost, ONNX Runtime, NumPy, pandas, pyarrow, SentencePiece, scikit-learn и SciPy. Версии локальной проверки указаны в overnight/runtime.json.

```bash
python overnight/predict_archive.py questions.csv result.csv --data /path/to/data --server /path/to/llama-server
```

Скрипт строит индекс из корпуса и учится только на официальном train. На новых вопросах сначала подбирает посты на допустимую дату, извлекает числа и даты, затем читает посты моделью Qwen 4B. Вызовы модели идут через Unix-сокет. Для временных файлов нужен свободный диск рядом с result.csv.
''')
with zipfile.ZipFile(tmp) as z:
    failed=z.testzip()
    assert failed is None,failed
assert tmp.stat().st_size<=2_000_000_000, tmp.stat().st_size
tmp.replace(target)
with target.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
info={'archive':target.name,'size':target.stat().st_size,'sha256':digest,'contains_official_data':False}
(folder/'strict-package.json').write_text(json.dumps(info,indent=2)+'\n')
print(info)
