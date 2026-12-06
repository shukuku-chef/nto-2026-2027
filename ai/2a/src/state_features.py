"""Extract intermediate entailment representations from the packaged ModernBERT on official source/claim pairs."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
from compact import restore
import finetune as ft

root=Path(__file__).resolve().parent
weights=root/'modern-weights'
ft.seed(42);torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
cfg.reference_compile=False;cfg._attn_implementation='sdpa'
net=AutoModelForSequenceClassification.from_config(cfg)
net.load_state_dict(restore(weights/'modern-int4.safetensors'))
net=net.eval().to(device)
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
frame=pd.concat([tr,te],ignore_index=True)
posts=[];claims=[]
for post,claim in zip(frame.text,frame.claim):
    aliases={}
    def alias(m):return aliases.setdefault(m.group(),'объект '+str(len(aliases)+1))
    post=re.sub(r'⟦[^⟧]+⟧',alias,ft.context(post,claim));claim=re.sub(r'⟦[^⟧]+⟧',alias,claim)
    posts.append(post);claims.append(claim)
enc=tok(posts,claims,truncation=True,max_length=240)
ordered=sorted(range(len(posts)),key=lambda i:len(enc.input_ids[i]))
layers=[5,11,17,22]
# Fixed random projection reduces storage for mean token vectors while keeping layer-specific CLS intact.
rng=np.random.default_rng(42)
projection=torch.as_tensor(rng.normal(0,1/np.sqrt(160),size=(cfg.hidden_size,160)).astype('f'),device=device)
features=np.empty((len(frame),len(layers)*(cfg.hidden_size+320)),dtype=np.float16)
with torch.inference_mode():
    for start in range(0,len(frame),16):
        ids=ordered[start:start+16]
        x=tok.pad([{k:v[i] for k,v in enc.items() if k!='token_type_ids'} for i in ids],return_tensors='pt',pad_to_multiple_of=8).to(device)
        sides=np.full(tuple(x.input_ids.shape),-1,dtype=np.int8)
        for j,i in enumerate(ids):
            seq=enc.sequence_ids(i)
            sides[j,:len(seq)]=[-1 if v is None else v for v in seq]
        sides=torch.as_tensor(sides,device=device)
        with torch.autocast(device,enabled=device=='cuda'):out=net(**x,output_hidden_states=True)
        cols=[]
        for layer in layers:
            h=out.hidden_states[layer].float()
            means=[]
            for side in [0,1]:
                mask=(sides==side).float();means.append((h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None].clamp_min(1))
            cols.extend([h[:,0],(means[1]-means[0])@projection,(means[1]*means[0])@projection])
        v=torch.cat(cols,1)
        if not torch.isfinite(v).all():raise ValueError('Nonfinite intermediate representations')
        features[ids]=v.half().cpu().numpy()
        if start%1600==0:print('state features',start,len(frame),flush=True)
np.save(root/'modern-states.npy',features)
print('state features done',features.shape,flush=True)
