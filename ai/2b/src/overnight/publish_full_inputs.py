from pathlib import Path
import json
import zipfile
root=Path(__file__).resolve().parent
folder=root/'kaggle/full-input'
with zipfile.ZipFile(root/'deploy/2b-full.zip') as source,zipfile.ZipFile(folder/'ensemble.zip','w',zipfile.ZIP_DEFLATED) as out:
    for name in source.namelist():
        if name.startswith(('e5-fp16/','qwen-nf4/','models/dense-adapter-4/','models/retriever/')):continue
        dest='ensemble-predict.py' if name=='predict.py' else name
        out.writestr('ensemble/'+dest,source.read(name))
(folder/'dataset-metadata.json').write_text(json.dumps({'id':'shukuku/nto-private-ensemble-components','title':'NTO private ensemble components','licenses':[{'name':'other'}]}))
