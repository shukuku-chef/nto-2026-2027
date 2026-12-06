"""Recover source embeddings for official output tokens added to the archive vocabulary."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import struct
import requests
import torch
from safetensors.torch import load_file,save_file
from compact_embedding import pack,unpack

base=Path(__file__).resolve().parent/'nf4-compact'
out=base/'canonical'
out.mkdir(exist_ok=True)
original=json.loads((base/'vocabulary.json').read_text())
new=json.loads((base/'vocabulary-canonical.json').read_text())
previous={t:i for i,t in enumerate(original['ids'])}
missing=sorted(set(new['ids'])-previous.keys())
source=json.loads((base/'source.json').read_text())
url=f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/model.safetensors-00001-of-00002.safetensors"
def fetch(start,end):
    for attempt in range(3):
        try:
            r=requests.get(url+f'?rowrange={start}-{end}',headers={'Range':f'bytes={start}-{end}'},timeout=(12,35))
            r.raise_for_status()
            assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
            assert len(r.content)==end-start+1
            return r.content
        except (requests.RequestException,AssertionError):
            if attempt==2:raise
size=struct.unpack('<Q',fetch(0,7))[0]
header=json.loads(fetch(8,7+size))
meta=header['model.language_model.embed_tokens.weight']
key='model.embed_tokens.weight'
width=meta['shape'][1]
assert meta['dtype']=='BF16' and width==2560
offset=8+size+meta['data_offsets'][0]
def row(i):
    start=offset+i*2*width
    return i,torch.frombuffer(bytearray(fetch(start,start+2*width-1)),dtype=torch.bfloat16).half()
old=load_file(str(base/'model/part-1-0000.safetensors'))[key]
checks=[original['ids'][0],original['ids'][len(previous)//2],original['ids'][-1]]
with ThreadPoolExecutor(max_workers=4) as pool:
    recovered=dict(pool.map(row,missing+checks))
for i in checks:assert torch.equal(old[previous[i]],recovered[i])
table=torch.stack([old[previous[i]] if i in previous else recovered[i] for i in new['ids']])
save_file({key:table},str(out/'part-1-0000.safetensors'),metadata={'format':'pt'})
(out/'vocabulary.json').write_text(json.dumps(new))
config=json.loads((base/'model/config.json').read_text())
config['vocab_size']=len(new['ids'])
for n in ('bos_token_id','pad_token_id','eos_token_id'):
    if config.get(n) is not None:config[n]=new['ids'].index(original['ids'][config[n]])
(out/'config.json').write_text(json.dumps(config,indent=2))
pack(out/'part-1-0000.safetensors',out/'vocabulary.json',out/'embedding.npz')
unpack(out/'embedding.npz',out/'embedding-runtime.safetensors')
assert len(table)==config['vocab_size']
print('added',len(missing),'removed',len(set(previous)-set(new['ids'])),'verified reference rows',len(checks),flush=True)
