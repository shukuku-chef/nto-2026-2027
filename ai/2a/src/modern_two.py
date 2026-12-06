"""Compact a second Russian NLI verifier to two bits and extract its independent frozen scores."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import re
import shutil
import zipfile
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
import finetune as ft
from transfer_edits import spans

root=Path(__file__).resolve().parent
dest=root/'modern-two-weights';src=root/'modern-source'
levels=torch.tensor([-1.5104,-.4528,.4528,1.5104])
def pack():
    dest.mkdir(exist_ok=True)
    out={}
    with safe_open(src/'model.safetensors',framework='pt') as f:
        for name in f.keys():
            tensor=f.get_slice(name);shape=tensor.get_shape()
            if len(shape)!=2 or shape[1]%128:
                out[name]=f.get_tensor(name).half();continue
            codes=[];scales=[]
            for lo in range(0,shape[0],256):
                x=tensor[lo:lo+256].float();g=x.reshape(-1,128)
                scale=g.square().mean(1,keepdim=True).sqrt().clamp_min(1e-9)
                for _ in range(3):
                    norm=g/scale
                    bins=(norm>-.9816).to(torch.uint8)+(norm>0).to(torch.uint8)+(norm>.9816).to(torch.uint8)
                    v=levels[bins.long()]
                    scale=((v*g).sum(1,keepdim=True)/v.square().sum(1,keepdim=True)).clamp_min(1e-9)
                norm=g/scale
                bins=(norm>-.9816).to(torch.uint8)+(norm>0).to(torch.uint8)+(norm>.9816).to(torch.uint8)
                q=bins.reshape(len(x),-1,4)
                codes.append(q[:,:,0]|(q[:,:,1]<<2)|(q[:,:,2]<<4)|(q[:,:,3]<<6));scales.append(scale.reshape(len(x),-1).half())
            out[name]=torch.cat(codes);out[name+'.scale2']=torch.cat(scales)
    save_file(out,str(dest/'modern-int2.safetensors'))
    for name in ['config.json','tokenizer_config.json','tokenizer.json']:shutil.copy2(src/name,dest/name)
    with zipfile.ZipFile(root/'modern-two-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in dest.iterdir():z.write(p,'modern-two-weights/'+p.name)
    print('modern two-bit bytes',(root/'modern-two-offline.zip').stat().st_size,flush=True)
def infer():
    cfg=AutoConfig.from_pretrained(dest,local_files_only=True);cfg.reference_compile=False;cfg._attn_implementation='sdpa'
    net=AutoModelForSequenceClassification.from_config(cfg)
    with torch.no_grad(),safe_open(dest/'modern-int2.safetensors',framework='pt') as f:
        names=set(f.keys())
        for name,t in net.named_parameters():
            if name+'.scale2' not in names:
                t.copy_(f.get_tensor(name));continue
            codes=f.get_slice(name);scales=f.get_slice(name+'.scale2')
            for lo in range(0,len(t),256):
                data=codes[lo:lo+256]
                q=torch.stack([(data>>(2*j))&3 for j in range(4)],dim=-1)
                restored=(levels[q.long()].reshape(len(q),-1,128)*scales[lo:lo+256,:,None]).reshape(len(q),-1)
                t[lo:lo+len(q)].copy_(restored)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    net.eval().to(dev)
    if dev=='cuda':net.half()
    tok=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    df=pd.concat([pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')],ignore_index=True)
    rows={}
    for post,g in df.groupby('text',sort=False):
        words={i:[w[0] for w in spans(c)] for i,c in g.claim.items()}
        parts=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',post) if s.strip()] or [post]
        for i,c in g.claim.items():
            a=words[i];b=max((v for j,v in words.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            m=SequenceMatcher(None,a,b,autojunk=False);ed=[]
            if m.ratio()>.46:
                for op,l,h,k,z in m.get_opcodes():
                    if op!='equal':ed.extend(a[l:h]+b[k:z])
            stem,other=ft.stem(c),ft.stem(' '.join(ed))
            best=sorted(range(len(parts)),key=lambda j:len(stem&ft.stem(parts[j]))+2*len(other&ft.stem(parts[j])),reverse=True)
            rows[i]=(ft.norm(' '.join(parts[k] for k in sorted(best[:3]))),ft.norm(c))
    data=[rows[i] for i in df.index]
    enc=tok([a for a,b in data],[b for a,b in data],truncation=True,max_length=208)
    order=np.argsort([len(s) for s in enc['input_ids']],kind='stable');out=np.empty((len(df),3),dtype='f')
    with torch.inference_mode():
        for lo in range(0,len(order),12):
            ix=order[lo:lo+12]
            x=tok.pad([{k:v[i] for k,v in enc.items() if k!='token_type_ids'} for i in ix],return_tensors='pt',pad_to_multiple_of=8).to(dev)
            z=net(**x).logits.float()
            if not torch.isfinite(z).all():raise ArithmeticError('Nonfinite frozen scores')
            out[ix]=z.cpu().numpy()
    np.save(root/'modern-two-nli.npy',out)
    print('modern two-bit inference complete',out.shape,flush=True)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=['pack','infer']);args=p.parse_args();torch.set_num_threads(2);ft.seed(42)
    (pack if args.mode=='pack' else infer)()
