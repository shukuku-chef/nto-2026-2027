"""Use compressed public entailment, retrieval or question-answering heads on the official post."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
import re
import gc

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoModelForQuestionAnswering, AutoTokenizer
from compact import restore
import finetune as ft
from transfer_edits import spans

root=Path(__file__).resolve().parent

def load_model(kind):
    folder=root/(kind+'-delta')
    cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
    if kind=='search':
        cfg.reference_compile=False;cfg._attn_implementation='sdpa'
        w=root/'modern-weights'
        base=restore(w/'modern-int4.safetensors')
    else:
        w=root/'weights'
        base=ft.init_model().state_dict()
    cls=AutoModelForQuestionAnswering if kind=='answer' else AutoModelForSequenceClassification
    model=cls.from_config(cfg)
    factors=load_file(str(folder/'delta.safetensors'))
    with torch.no_grad():
        for name,param in model.named_parameters():
            if 'full.'+name in factors:
                value=factors.pop('full.'+name)
            else:
                value=base[name]
                if 'left.'+name in factors:
                    value=value.float()+factors.pop('left.'+name).float()@factors.pop('right.'+name).float()
            param.copy_(value)
    if factors and any(not k.endswith(('position_ids','token_type_ids')) for k in factors):
        raise ValueError('Unused delta keys: '+str(list(factors)[:3]))
    del base,factors;gc.collect()
    return model.eval(),AutoTokenizer.from_pretrained(w,local_files_only=True)

def descriptions(frame):
    result={}
    for post,group in frame.groupby('text',sort=False):
        fragments={i:spans(s) for i,s in group.claim.items()}
        words={i:[u[0] for u in f] for i,f in fragments.items()}
        parts=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',post) if s.strip()] or [post]
        for i,claim in group.claim.items():
            a=words[i]
            j=max((k for k in words if k!=i),key=lambda k:SequenceMatcher(None,a,words[k],autojunk=False).ratio(),default=None)
            edit=[];alternative=[];masked=claim
            if j is not None:
                m=SequenceMatcher(None,a,words[j],autojunk=False)
                if m.ratio()>=.46:
                    for op,l,h,k,z in reversed(m.get_opcodes()):
                        if op=='equal':continue
                        if h>l:
                            low=fragments[i][l][1];high=fragments[i][h-1][2]
                            edit.insert(0,claim[low:high]);masked=masked[:low]+' какая деталь '+masked[high:]
                        if k<z:alternative.insert(0,' '.join(words[j][k:z]))
            query=ft.stem(masked);details=ft.stem(' '.join(edit+alternative))
            order=sorted(range(len(parts)),key=lambda k:(len(query&ft.stem(parts[k]))+1.2*len(details&ft.stem(parts[k])))/(4+len(parts[k].split()))**.25,reverse=True)
            focus=' '.join(parts[k] for k in sorted(order[:3]))
            pair=(parts[order[0]],parts[order[min(1,len(order)-1)]])
            result[i]=(ft.norm(focus),ft.norm(claim),ft.norm(masked),ft.norm(' '.join(edit)),ft.norm(' '.join(alternative)),*[ft.norm(s) for s in pair])
    return [result[i] for i in frame.index]

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['binary','search','answer']);args=p.parse_args()
    ft.seed(42);torch.set_num_threads(2)
    tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
    rows=descriptions(pd.concat([tr,te],ignore_index=True))
    model,tok=load_model(args.kind);dev='cuda' if torch.cuda.is_available() else 'cpu'
    model=model.to(dev);lookup={};indices=[]
    def add(a,b):
        pair=(a,b)
        if pair not in lookup:lookup[pair]=len(lookup)
        return lookup[pair]
    for source,claim,masked,own,other,first,second in rows:
        if args.kind=='answer':
            indices.append([add(masked.strip(' .')+'?',source),add(claim.strip(' .')+'?',source)])
        else:
            views=[(source,claim),(first,claim),(second,claim),(source,masked),(source,own or claim),(source,other or claim),(claim,source)]
            if args.kind=='search':views=[(b,a) for a,b in views]
            indices.append([add(a,b) for a,b in views])
    pairs=list(lookup);order=sorted(range(len(pairs)),key=lambda k:len(pairs[k][0])+len(pairs[k][1]))
    items=[None]*len(pairs);answers=[None]*len(pairs)
    with torch.inference_mode():
        for lo in range(0,len(order),16):
            ids=order[lo:lo+16];left,right=zip(*(pairs[i] for i in ids))
            inp=tok(list(left),list(right),padding=True,truncation=True,max_length=240,return_tensors='pt',return_offsets_mapping=args.kind=='answer')
            if args.kind=='answer':
                offsets=inp.pop('offset_mapping').numpy()
                source=np.array([[k==1 for k in inp.sequence_ids(i)] for i in range(len(ids))])
            if args.kind=='search':inp.pop('token_type_ids',None)
            with torch.autocast(dev,enabled=dev=='cuda'):out=model(**inp.to(dev))
            if args.kind=='answer':
                start=out.start_logits.float().cpu().numpy();end=out.end_logits.float().cpu().numpy()
                if not np.isfinite(start).all() or not np.isfinite(end).all():raise ValueError('Invalid span score')
                for b,idx in enumerate(ids):
                    valid=np.flatnonzero(source[b]);options=[]
                    for a in valid:
                        cand=valid[(valid>=a)&(valid<a+12)]
                        if len(cand):
                            k=cand[np.argmax(end[b,cand])];options.append((start[b,a]+end[b,k],a,k))
                    if not options:answers[idx]='';items[idx]=[0.,0.];continue
                    score,a,k=max(options);answers[idx]=right[b][offsets[b,a,0]:offsets[b,k,1]]
                    items[idx]=[score,score-start[b,0]-end[b,0]]
            else:
                logits=out.logits.float().cpu().numpy()
                if not np.isfinite(logits).all():raise ValueError('Invalid entailment score')
                for b,idx in enumerate(ids):items[idx]=logits[b]
            if lo%4800==0:print(args.kind,lo,len(order),flush=True)
    raw=np.array(items,dtype=np.float32)[np.array(indices)]
    feats=[raw.reshape(len(raw),-1)]
    if args.kind=='answer':
        match=[]
        for ii,(_,claim,_,own,other,_,_) in zip(indices,rows):
            vals=[]
            for k in ii:
                a=ft.stem(answers[k])
                for target in (claim,own,other):
                    b=ft.stem(target);vals.extend([len(a&b)/max(1,len(a)),len(a&b)/max(1,len(b)),SequenceMatcher(None,answers[k].lower(),target.lower(),autojunk=False).ratio()])
            match.append(vals)
        feats.append(np.asarray(match))
    else:feats.extend([raw[:,0]-raw[:,3],raw[:,4]-raw[:,5]])
    out=np.column_stack(feats);np.save(root/(args.kind+'-signals.npy'),out)
    print(args.kind,'output',out.shape,flush=True)
if __name__=='__main__':main()
