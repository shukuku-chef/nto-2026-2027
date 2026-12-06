"""Convert the official Qwen checkpoint one matrix at a time; exclude image weights."""
from pathlib import Path
import hashlib
import json
import os
import struct
import time
import numpy as np
import requests
import torch
from bitsandbytes.functional import quantize_4bit
from safetensors.torch import save_file
from transformers import Qwen3_5TextConfig

root=Path(__file__).resolve().parent
out=root/'nf4-compact'
out.mkdir(exist_ok=True)
model=out/'model'
model.mkdir(exist_ok=True)
vocab=json.loads((out/'vocabulary.json').read_text())
selected=np.array(vocab['ids'])
source='Qwen/Qwen3.5-4B'
revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
url='https://huggingface.co/'+source+'/resolve/'+revision+'/'
hashes=['26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61','cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188']
cfg=requests.get(url+'config.json',timeout=30).json()
text_config=Qwen3_5TextConfig.from_dict(cfg['text_config'])
text_config.vocab_size=len(selected)
text_config.tie_word_embeddings=True
text_config.architectures=['Qwen3_5ForCausalLM']
base=Path(root.parent/'qwen-nf4')
text_config.quantization_config=json.loads((base/'config.json').read_text())['quantization_config']
for n in ('pad_token_id','bos_token_id','eos_token_id'):
    v=getattr(text_config,n,None)
    if v is not None:setattr(text_config,n, int(np.where(selected==v)[0][0]) if v in selected else None)
text_config.save_pretrained(model)
weights={}
def save(name,tensors,file):
    dest=model/file
    tmp=dest.with_suffix('.tmp')
    save_file(tensors,str(tmp),metadata={'format':'pt'})
    tmp.replace(dest)
    for k in tensors:weights[k]=file
dtype_map={'BF16':torch.bfloat16,'F16':torch.float16,'F32':torch.float32}
for shard,expected in enumerate(hashes,1):
    filename=f'model.safetensors-{shard:05d}-of-00002.safetensors'
    with requests.get(url+filename+'?download=true',stream=True,timeout=(30,160)) as res:
        res.raise_for_status()
        assert res.status_code==200
        dig=hashlib.sha256()
        def take(n):
            data=res.raw.read(n)
            if len(data)!=n:raise EOFError(f'incomplete source shard {shard}')
            dig.update(data)
            return data
        header=json.loads(take(struct.unpack('<Q',take(8))[0]))
        items=sorted(((k,v) for k,v in header.items() if k!='__metadata__'),key=lambda kv:kv[1]['data_offsets'][0])
        pos=0
        for seq,(key,meta) in enumerate(items):
            left,right=meta['data_offsets'];assert left==pos
            pos=right
            n=right-left
            file=f'part-{shard}-{seq:04d}.safetensors'
            if not key.startswith('model.language_model.'):
                while n:
                    size=min(n,4_194_304);take(size);n-=size
                continue
            name='model.'+key.removeprefix('model.language_model.')
            shape=meta['shape'];dtype=dtype_map[meta['dtype']]
            if name=='model.embed_tokens.weight':
                rows=[]
                for idx in range(0,shape[0],1024):
                    width=min(1024,shape[0]-idx)
                    b=bytearray(take(width*shape[1]*torch.empty((),dtype=dtype).element_size()))
                    chunk=torch.frombuffer(b,dtype=dtype).reshape(width,shape[1])
                    pick=selected[(selected>=idx)&(selected<idx+width)]-idx
                    if len(pick):rows.append(chunk[pick].half().clone())
                table=torch.cat(rows)
                # Retain exact FP16 embeddings in the evaluation checkpoint. Distribution can encode them separately.
                save(name,{name:table},file)
            else:
                x=torch.frombuffer(bytearray(take(n)),dtype=dtype).reshape(shape).half()
                if len(shape)==2 and name.endswith('.weight'):
                    packed,state=quantize_4bit(x,blocksize=64,compress_statistics=True,quant_type='nf4')
                    tensors={name:packed}
                    tensors.update({name+'.'+k:v for k,v in state.as_dict(packed=True).items()})
                else:tensors={name:x}
                save(name,tensors,file)
            if seq%80==0:print(shard,seq,len(items),flush=True)
        assert not res.raw.read(1) and dig.hexdigest()==expected,(dig.hexdigest(),expected)
    print('verified',filename,expected,flush=True)
index=dict(metadata={'total_size':sum(p.stat().st_size for p in model.glob('*.safetensors'))},weight_map=weights)
(model/'model.safetensors.index.json').write_text(json.dumps(index))
(out/'source.json').write_text(json.dumps(dict(repo=source,revision=revision,source_sha256=hashes),indent=2))
print('complete',index['metadata'],flush=True)
