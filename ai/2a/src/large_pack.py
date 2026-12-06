"""Compact XLM-R NLI for the offline 200 MB submission budget."""
from pathlib import Path
import shutil,zipfile
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
import finetune as ft
from augment import augment

root=Path(__file__).resolve().parent
src=root/'source'
weights=root/'large-weights';weights.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
tr=pd.read_csv(root/'data/train.csv',dtype=str)
keep=set(range(8000))|set(tok.all_special_ids)
for df in (tr,augment(tr).reset_index(drop=True)):
    a,b=ft.prepare(df)
    for texts in (a,b):
        for start in range(0,len(texts),64):
            keep.update(int(t) for row in tok(texts[start:start+64],add_special_tokens=True,verbose=False)['input_ids'] for t in row)
state={}
def q4(v):
    g=v.float().reshape(-1,64)
    scale=g.abs().amax(1,keepdim=True).clamp_min(1e-9)/7
    q=((g/scale).round().clamp(-7,7)+8).to(torch.uint8)
    return ((q[:,::2]<<4)|q[:,1::2]).reshape(len(v),-1),scale.reshape(len(v),-1).half()
with safe_open(src/'model.safetensors',framework='pt',device='cpu') as f:
    for name in f.keys():
        v=f.get_tensor(name)
        if v.ndim!=2 or v.shape[1]%64 or not v.is_floating_point():
            state[name]=v.half() if v.is_floating_point() else v
            continue
        is_embed=name.endswith('word_embeddings.weight')
        if is_embed:
            ids=torch.tensor(sorted(i for i in keep if i<len(v)))
            is_hot=torch.zeros(len(v),dtype=torch.bool);is_hot[ids]=True
            cold_bits=[];cold_means=[]
        codes=[];scales=[]
        for lo in range(0,len(v),512):
            chunk=v[lo:lo+512]
            if is_embed:
                select=is_hot[lo:lo+len(chunk)]
                cold=chunk[~select].float()
                bits=(cold>0).to(torch.uint8).reshape(len(cold),v.shape[1]//8,8)
                cold_bits.append(sum(bits[:,:,j]<<j for j in range(8)));cold_means.append(cold.abs().mean(1).half())
                chunk=chunk[select]
            if len(chunk):
                q,s=q4(chunk)
                codes.append(q);scales.append(s)
        state[name]=torch.cat(codes);state[name+'.scale4']=torch.cat(scales)
        if is_embed:
            state['_cold_embeddings']=torch.cat(cold_bits)
            state['_cold_means']=torch.cat(cold_means)
            state['_retained_token_ids']=ids.int()
            state['_vocab_size_and_unk']=torch.tensor([len(v),tok.unk_token_id])
            print('retained',len(ids),'vocab',len(v),flush=True)
save_file(state,str(weights/'large-int4.safetensors'))
for name in ['sentencepiece.bpe.model','config.json','special_tokens_map.json','tokenizer_config.json']:
    if (src/name).exists():shutil.copy2(src/name,weights/name)
with zipfile.ZipFile(root/'reference-large-nli.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in weights.iterdir():z.write(p,'large-weights/'+p.name)
size=(root/'reference-large-nli.zip').stat().st_size
print('large archive',size,flush=True)
