from pathlib import Path
import hashlib,json,os
import requests

here=Path(__file__).resolve().parent
repo='unsloth/Qwen3.5-4B-GGUF'
name='Qwen3.5-4B-UD-IQ2_M.gguf'
api='https://huggingface.co/api/models/'+repo
meta=requests.get(api,timeout=30)
meta.raise_for_status()
revision=meta.json()['sha']
files=requests.get(api+'/tree/'+revision,timeout=30)
files.raise_for_status()
item=next(f for f in files.json() if f['path']==name)
folder=here/'gguf'
folder.mkdir(exist_ok=True)
tmp=folder/(name+'.part')
with requests.get('https://huggingface.co/'+repo+'/resolve/'+revision+'/'+name,stream=True,timeout=120) as r:
    r.raise_for_status()
    digest=hashlib.sha256()
    with tmp.open('wb') as stream:
        for chunk in r.iter_content(2**20):
            stream.write(chunk)
            digest.update(chunk)
assert tmp.stat().st_size==item['size'] and digest.hexdigest()==item['lfs']['oid']
os.replace(tmp,folder/name)
(folder/'weights.json').write_text(json.dumps(dict(repo=repo,revision=revision,name=name,sha256=digest.hexdigest()),indent=2))
