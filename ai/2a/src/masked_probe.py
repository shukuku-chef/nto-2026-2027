"""Use a frozen Russian masked language model to score disputed words given the source and without it."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import os
import shutil
import zipfile
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig,AutoTokenizer,AutoModelForMaskedLM
from compact import pack as quantize,restore
from transfer_edits import spans
import finetune as ft

root=Path(__file__).resolve().parent;dest=root/'masked-weights'
def pack():
    from huggingface_hub import snapshot_download
    source=root/'masked-source';dest.mkdir(exist_ok=True)
    snapshot_download('deepvk/RuModernBERT-small',revision='06d09cc59b2c4f61cb84e398e96e17aeead5b8b8',local_dir=str(source),allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json'])
    quantize(source/'model.safetensors',dest/'masked-int4.safetensors')
    for p in source.glob('*.json'):shutil.copy2(p,dest/p.name)
    with zipfile.ZipFile(root/'masked-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in dest.iterdir():z.write(p,'masked-weights/'+p.name)
    print('masked archive bytes',(root/'masked-offline.zip').stat().st_size,flush=True)
def infer():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and 'NTO_MASKED_FRACTION' in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ['NTO_MASKED_FRACTION']))
    cfg=AutoConfig.from_pretrained(dest,local_files_only=True);cfg.reference_compile=False;cfg._attn_implementation='sdpa'
    net=AutoModelForMaskedLM.from_config(cfg)
    state=restore(dest/'masked-int4.safetensors')
    inp='model.embeddings.tok_embeddings.weight';out='decoder.weight'
    if inp in state:state.setdefault(out,state[inp])
    if out in state:state.setdefault(inp,state[out])
    net.load_state_dict(state,strict=True);del state
    net.eval().to(device)
    if device=='cuda':net.half()
    tok=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    train,test=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
    df=pd.concat([train,test],ignore_index=True)
    entries=[];groups={}
    for doc,g in df.groupby('text',sort=False):
        terms={i:spans(ft.norm(c)) for i,c in g.claim.items()}
        for i,raw in g.claim.items():
            c=ft.norm(raw);a=[w[0] for w in terms[i]]
            b=max(([w[0] for w in terms[j]] for j in g.index if i!=j),key=lambda b:SequenceMatcher(None,a,b,autojunk=False).ratio(),default=[])
            m=SequenceMatcher(None,a,b,autojunk=False);marked=[]
            if m.ratio()>.45:
                for op,l,h,k,z in m.get_opcodes():
                    if op!='equal' and l<h:marked.extend(range(l,h))
            if not marked:
                seen=ft.stem(doc);marked=sorted(range(len(a)),key=lambda k:(a[k][:5] not in seen,len(a[k])),reverse=True)[:3]
            chars=[(terms[i][k][1],terms[i][k][2]) for k in marked if len(a[k])>1 or a[k].isdigit()]
            source=ft.norm(ft.context(doc,raw));indices=[]
            for control in (False,True):
                t=tok('' if control else source,c,return_offsets_mapping=True,truncation=True,max_length=240)
                offsets=t.pop('offset_mapping');sides=t.sequence_ids()
                selected=[k for k,((l,h),side) in enumerate(zip(offsets,sides)) if side==1 and any(l<end and h>start for start,end in chars)]
                if not selected:selected=[k for k,side in enumerate(sides) if side==1][:2]
                if not selected:raise ValueError('Empty claim token sequence')
                singles=list(dict.fromkeys([selected[0],selected[len(selected)//2],selected[-1]]))
                for mask in [selected[:16]]+[[k] for k in singles]:
                    st=list(t['input_ids']);target=[st[k] for k in mask]
                    for k in mask:st[k]=tok.mask_token_id
                    indices.append(len(entries));entries.append((st,mask,target))
            groups[i]=indices
    order=np.argsort([len(e[0]) for e in entries],kind='stable')
    feat=np.zeros((len(entries),4),dtype='f')
    with torch.inference_mode():
        for lo in range(0,len(order),16):
            ix=order[lo:lo+16];x=tok.pad({'input_ids':[entries[k][0] for k in ix]},return_tensors='pt',pad_to_multiple_of=8).to(device)
            h=net.model(**x).last_hidden_state
            jj=[];kk=[];tt=[]
            for j,k in enumerate(ix):
                pos,target=entries[k][1:];jj.extend([j]*len(pos));kk.extend(pos);tt.extend(target)
            logits=net.decoder(net.head(h[jj,kk])).float();logp=logits.log_softmax(1)
            target=torch.tensor(tt,device=device);scores=logp[torch.arange(len(tt),device=device),target]
            best=logp.max(1).values;offset=0
            for k in ix:
                size=len(entries[k][1]);v=scores[offset:offset+size];m=best[offset:offset+size]
                feat[k]=torch.stack([v.mean(),v.min(),(v-m).mean(),(v>=m-1e-4).float().mean()]).cpu().numpy();offset+=size
            if lo%6400==0:print('masked probes',lo,len(order),flush=True)
    output=[]
    for i in df.index:
        ix=groups[i];m=len(ix)//2
        own,control=feat[ix[:m]],feat[ix[m:]]
        def vector(a):return np.r_[a[0],a[1:].mean(0),a[1:].min(0)]
        output.append(np.r_[vector(own),vector(control),vector(own-control),m])
    np.save(root/'masked-probes.npy',np.array(output))
    print('masked probes finished',np.shape(output),flush=True)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=['pack','infer']);a=p.parse_args()
    torch.set_num_threads(2);ft.seed(42)
    (pack if a.mode=='pack' else infer)()
