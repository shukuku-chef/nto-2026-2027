"""Probe the semantic relation between alternative statements, in both directions and against common evidence."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
import finetune as ft
from relation import words,overlap,originals

root=Path(__file__).resolve().parent
arg=ArgumentParser();arg.add_argument('--compact',action='store_true');args=arg.parse_args()
if args.compact:
    ft.src=root/'compact-combined/weights';ft.packed=ft.src/'rubert-int8.safetensors'
dev='cuda' if torch.cuda.is_available() else 'cpu'
if dev=='cuda' and 'NTO_EDGE_FRACTION' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['NTO_EDGE_FRACTION']))
torch.set_num_threads(2);ft.seed(42)
model=ft.init_model().eval().to(dev)
if dev=='cuda':model.half()
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
df=pd.concat([pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')],ignore_index=True)
rows=[];edges=[];lex=[]
for doc,g in df.groupby('text',sort=False):
    p=words(doc);sentences=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',doc) if s.strip()] or [doc]
    for k,i in enumerate(g.index):
        for j in g.index[:k]:
            a,b=g.claim[i],g.claim[j];wa,wb=words(a),words(b)
            match=SequenceMatcher(None,wa,wb,autojunk=False);left=[];right=[];shared=[]
            for op,l,h,c,z in match.get_opcodes():
                if op=='equal':shared+=wa[l:h]
                else:left+=wa[l:h];right+=wb[c:z]
            anchor=ft.stem(' '.join(shared));scores=[len(anchor&ft.stem(s)) for s in sentences]
            source=' '.join(sentences[t] for t in sorted(np.argsort(scores,kind='stable')[-2:]))[:700]
            edges.append((i,j))
            def lexical(first,second):
                x=np.r_[overlap(first,p),originals(first,p)];z=np.r_[overlap(second,p),originals(second,p)]
                return np.r_[match.ratio(),len(g),len(shared),x,z,x-z]
            lex.append([lexical(left,right),lexical(right,left)])
            for first,second,u,v in [(a,b,left,right),(b,a,right,left)]:
                rows.extend([(ft.norm(first),ft.norm(second)),(ft.norm(source+' Допустим, что '+first),ft.norm(second)),
                             (ft.norm(' '.join(shared)+' '+ ' '.join(u)),ft.norm(' '.join(shared)+' '+' '.join(v)))])
tokens=tok([a for a,b in rows],[b for a,b in rows],max_length=206,truncation=True)
order=np.argsort([len(v) for v in tokens['input_ids']],kind='stable')
out=np.zeros((len(rows),3),dtype='f')
with torch.inference_mode():
    for lo in range(0,len(order),12):
        ix=order[lo:lo+12];x=tok.pad([{k:v[i] for k,v in tokens.items()} for i in ix],return_tensors='pt',pad_to_multiple_of=8).to(dev)
        out[ix]=model(**x).logits.float().cpu().numpy()
        if lo%7200==0:print('claim relations',lo,len(rows),flush=True)
name='compact-claim-relations.npz' if args.compact else 'claim-relations.npz'
np.savez(root/name,edges=edges,logits=out.reshape(len(edges),2,3,3),lex=np.asarray(lex,dtype='f'))
print('claim relations complete',len(edges),flush=True)
