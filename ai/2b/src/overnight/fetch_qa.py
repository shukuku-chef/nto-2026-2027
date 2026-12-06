import hashlib
import json
from pathlib import Path
import requests

here=Path(__file__).resolve().parent
models={'tiny':'Mathnub/rubert-tiny-sberquad-6ep-1','base':'MilyaShams/rubert-russian-qa-sberquad'}
for name,repo in models.items():
    folder=here/'qa-models'/name
    folder.mkdir(parents=True,exist_ok=True)
    api='https://huggingface.co/api/models/'+repo
    meta=requests.get(api,timeout=30)
    meta.raise_for_status()
    rev=meta.json()['sha']
    resp=requests.get(api+'/tree/'+rev,timeout=30)
    resp.raise_for_status()
    files=resp.json()
    allow={'config.json','vocab.txt','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
           'model.safetensors' if any(r['path']=='model.safetensors' for r in files) else 'pytorch_model.bin'}
    manifest={}
    for f in files:
        filename=f['path']
        if filename not in allow:continue
        tmp=folder/(filename+'.part')
        with requests.get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+filename,stream=True,timeout=120) as r:
            r.raise_for_status()
            h=hashlib.sha256()
            with tmp.open('wb') as out:
                for block in r.iter_content(2**20):
                    out.write(block);h.update(block)
        assert f['size']==tmp.stat().st_size
        if 'lfs' in f: assert f['lfs']['oid']==h.hexdigest()
        tmp.replace(folder/filename)
        manifest[filename]=h.hexdigest()
    (folder/'manifest.json').write_text(json.dumps(dict(repo=repo,revision=rev,files=manifest),indent=2))
    print(name,'ready',flush=True)
