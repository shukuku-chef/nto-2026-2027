"""Symmetric 4-bit groups of 64. This file also loads previously packed weights."""
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file

def pack(src,dest):
    if dest.exists():return
    state={}
    for k,v in load_file(str(src)).items():
        if v.ndim!=2 or v.shape[1]%64 or not torch.is_floating_point(v):
            state[k]=v
            continue
        codes=[];scales=[]
        for block in v.split(1024):
            g=block.float().reshape(-1,64)
            s=g.abs().amax(1,keepdim=True).clamp_min(1e-8)/7
            x=((g/s).round().clamp(-7,7)+8).to(torch.uint8)
            codes.append(((x[:,::2]<<4)|x[:,1::2]).reshape(block.shape[0],-1))
            scales.append(s.reshape(block.shape[0],-1).half())
        state[k]=torch.cat(codes);state[k+'.scale4']=torch.cat(scales)
    save_file(state,str(dest))

def restore(src):
    state=load_file(str(src))
    if '_retained_token_ids' in state:
        from prune import expand_rows
        state=expand_rows(state)
    out={}
    for k,v in state.items():
        if k.endswith('.scale4'):continue
        if k+'.scale4' not in state:
            out[k]=v
            continue
        scales=state[k+'.scale4']
        w=torch.empty((len(v),v.shape[1]*2))
        for i in range(0,len(v),1024):
            x=v[i:i+1024]
            q=torch.stack((x>>4,x&15),dim=-1).reshape(len(x),-1,64).float()-8
            w[i:i+len(x)]=(q*scales[i:i+len(x),:,None]).reshape(len(x),-1)
        out[k]=w
    return out
