"""Fine-tune RuModernBERT on factual alternatives and preserve scores from the unadapted verifier."""
from pathlib import Path
from difflib import SequenceMatcher
import gc
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
from compact import restore
import finetune as ft
from augment import augment
from transfer_edits import spans

root=Path(__file__).resolve().parent
weights=root/'modern-weights'
tr,te=[pd.read_csv(root/'data'/f'{part}.csv') for part in ('train','test')]
classes=['supported','contradicted','not_stated']
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
curriculum=os.getenv('NTO_MODERN_CURRICULUM')=='1'
prefix='modern-curriculum' if curriculum else 'modern'
rewrite=os.getenv('NTO_MODERN_PARAPHRASE')=='1'
train_windows=os.getenv('NTO_MODERN_TRAIN_WINDOWS')=='1'
if rewrite:
    prefix='modern-paraphrase'
if train_windows:
    prefix='modern-windows'
if os.getenv('NTO_MODERN_REFIT','cv')=='cv':
    training_seed=int(os.getenv('NTO_MODERN_SEED','1542'))
    if training_seed!=1542:
        prefix=f'{prefix}-seed-{training_seed}'
def initialize():
    cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
    cfg._attn_implementation='sdpa'
    cfg.reference_compile=False
    m=AutoModelForSequenceClassification.from_config(cfg)
    state=restore(weights/'modern-int4.safetensors')
    m.load_state_dict(state,strict=True);del state;gc.collect()
    return m.to(device)
def prepare(frame):
    rows={};plain={}
    for post,g in frame.groupby('text',sort=False):
        tokens={i:[w[0] for w in spans(c)] for i,c in g.claim.items()}
        parts=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',post) if s.strip()] or [post]
        for i,c in g.claim.items():
            a=tokens[i]
            b=max((t for j,t in tokens.items() if j!=i),key=lambda t:SequenceMatcher(None,a,t,autojunk=False).ratio(),default=[])
            alt=SequenceMatcher(None,a,b,autojunk=False);lhs=[];rhs=[]
            if alt.ratio()>.46:
                for tag,l,h,k,z in alt.get_opcodes():
                    if tag!='equal':lhs+=a[l:h];rhs+=b[k:z]
            stem=ft.stem(c);changed=ft.stem(' '.join(lhs+rhs))
            best=sorted(range(len(parts)),key=lambda j:len(stem&ft.stem(parts[j]))+2*len(changed&ft.stem(parts[j])),reverse=True)
            focus=' '.join(parts[k] for k in sorted(best[:3]))
            source=post if len(post)<1250 else focus
            detail=(' Варианты детали: '+' '.join(lhs)+' / '+' '.join(rhs)+'.') if lhs or rhs else ''
            rows[i]=(ft.norm(source),ft.norm(c+detail));plain[i]=(ft.norm(focus),ft.norm(c))
    def encode(items,maxlen):
        ordered=[items[i] for i in frame.index]
        enc=tok([a for a,b in ordered],[b for a,b in ordered],truncation=True,max_length=maxlen)
        return [{k:v[i] for k,v in enc.items() if k!='token_type_ids'} for i in range(len(frame))]
    return encode(rows,256),encode(plain,208)
def collate(rows):
    docs,labels=zip(*rows)
    return tok.pad(docs,return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor(labels,device=device)
def infer(net,docs,logits=False):
    net.eval();pred=[]
    with torch.inference_mode():
        for x,_ in DataLoader([(d,0) for d in docs],batch_size=24,collate_fn=collate):
            with torch.autocast(device,enabled=device=='cuda'):p=net(**x).logits.float()
            if not torch.isfinite(p).all():raise FloatingPointError('nonfinite modern logits')
            pred.append((p if logits else p.softmax(1)).cpu().numpy())
    return np.concatenate(pred)
def main():
    train,plain=prepare(tr);test,plain_test=prepare(te);oof=np.zeros((len(tr),3));tests=[]
    if train_windows:
        from window_view import evidence_window
        windows=evidence_window(tr,tok)
        window_test=evidence_window(te,tok)
    variants=[];has_variant=np.zeros(len(tr),dtype=bool)
    if rewrite:
        table=pd.read_csv(root/'paraphrased-train.csv',dtype=str,keep_default_na=False)
        if table.id.tolist()!=tr.id.astype(str).tolist():raise ValueError('Paraphrase IDs do not match train')
        has_variant=table.variant.ne('').to_numpy()
        if int(has_variant.sum())<300:raise ValueError('Too few verified paraphrases')
        changed=tr.copy()
        changed.loc[has_variant,'claim']=table.loc[has_variant,'variant']
        variants,_=prepare(changed)
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text))
    mode=os.getenv('NTO_MODERN_REFIT','cv')
    refit_seed=int(os.getenv('NTO_MODERN_SEED','1542'))
    if mode=='pilot':
        from sklearn.model_selection import GroupShuffleSplit
        fit,held=folds[0]
        inner,_=next(GroupShuffleSplit(n_splits=1,train_size=2/3,random_state=42).split(fit,groups=tr.text.iloc[fit]))
        folds=[(fit[inner],held)]
    elif mode=='full':
        folds=[(np.arange(len(tr)),np.array([],dtype=int))]
    elif mode!='cv':raise ValueError(mode)
    run_prefix=prefix if mode=='cv' else f'{prefix}-{mode}-{refit_seed}'
    for fold,(fit,held) in enumerate(folds):
        ft.seed(refit_seed+fold);cache=root/f'{run_prefix}-fold-{fold}.npz'
        if cache.exists():
            z=np.load(cache);oof[held]=z['valid'];tests.append(z['test']);continue
        syn=augment(tr.iloc[fit]).reset_index(drop=True)
        aux,_=prepare(syn)
        sylab=pd.Categorical(syn.label,categories=classes).codes.astype(int)
        if rewrite:
            selected=fit[has_variant[fit]]
            aux.extend(variants[i] for i in selected)
            sylab=np.r_[sylab,y[selected]]
        net=initialize()
        if not (root/'modern-nli.npy').exists():
            frozen=infer(net,plain+plain_test,logits=True)
            np.save(root/'modern-nli.npy',frozen)
            print('modern frozen F1',f1_score(y,frozen[:len(tr)].argmax(1),average='macro'),flush=True)
        optimizer=torch.optim.AdamW(net.parameters(),lr=1.5e-5,weight_decay=.015)
        rng=np.random.default_rng(refit_seed+fold)
        curriculum_rows=[]
        if curriculum:
            from synthetic_sentences import build
            extra=build(tr.iloc[fit],seed=1542+fold)
            ex,_=prepare(extra)
            curriculum_rows=list(zip(ex,pd.Categorical(extra.label,categories=classes).codes.astype(int)))
        size=len(fit)+len(aux)
        extra_counts=[min(len(curriculum_rows),int(size*f)) for f in [1.,.45,.2,0.,0.]]
        batch=int(os.getenv('NTO_MODERN_BATCH','12'))
        if batch<=0 or 12%batch:raise ValueError('Microbatch must divide the nominal batch of twelve')
        steps=sum((size+k+11)//12 for k in extra_counts)
        sched=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda k:min((k+1)/max(1,.07*steps),max(.08,(steps-k)/(.93*steps))))
        scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
        vv=[];tt=[]
        for epoch in range(5):
            # Original NLI phrasing remains in each epoch, reducing dependence on lexical cue presence.
            rows=[(plain[i] if rng.random()<.22 else train[i],int(y[i])) for i in fit]+list(zip(aux,sylab))
            if train_windows:
                for j,i in enumerate(fit):
                    if rng.random()<.25:
                        rows[j]=(windows[i],int(y[i]))
            if extra_counts[epoch]:
                rows.extend(curriculum_rows[k] for k in rng.choice(len(curriculum_rows),extra_counts[epoch],replace=False))
            loader=DataLoader(rows,batch_size=batch,shuffle=True,collate_fn=collate)
            net.train()
            optimizer.zero_grad(set_to_none=True)
            for j,(x,label) in enumerate(loader):
                with torch.autocast(device,enabled=device=='cuda'):
                    loss=torch.nn.functional.cross_entropy(net(**x).logits,label,label_smoothing=.02)
                group_start=(j*batch//12)*12
                group_size=min(12,len(rows)-group_start)
                if batch!=12:loss=loss*(len(label)/group_size)
                scaler.scale(loss).backward()
                if (j+1)*batch%12 and j+1!=len(loader):continue
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(net.parameters(),1)
                previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
                if scaler.get_scale()>=previous:sched.step()
                optimizer.zero_grad(set_to_none=True)
            if len(held):
                v=infer(net,[train[i] for i in held])
                print(run_prefix,fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
            else:
                v=np.empty((0,3),dtype='f')
                print(run_prefix,'epoch',epoch+1,'completed',flush=True)
            if epoch>=3:
                t=infer(net,test)
                if train_windows:
                    if len(held):
                        v=.5*v+.25*infer(net,[plain[i] for i in held])+.25*infer(net,[windows[i] for i in held])
                        print(run_prefix,fold,'mixed views',epoch+1,f1_score(y[held],v.argmax(1),average='macro'),flush=True)
                    t=.5*t+.25*infer(net,plain_test)+.25*infer(net,window_test)
                    from safetensors.torch import save_model
                    destination=root/('trained-windows' if mode=='cv' else 'trained-'+run_prefix)
                    destination.mkdir(exist_ok=True)
                    checkpoint=destination/f'fold-{fold}-epoch-{epoch+1}.safetensors'
                    pending=checkpoint.with_suffix('.partial')
                    save_model(net,str(pending))
                    pending.replace(checkpoint)
                vv.append(v);tt.append(t)
        v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(cache,valid=v,test=t)
        del net,optimizer,sched,scaler;gc.collect();torch.cuda.empty_cache()
    if mode=='cv':
        np.savez(root/f'{prefix}-probs.npz',train=oof,test=np.mean(tests,0))
        print(prefix,'grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)
    elif mode=='pilot':
        held=folds[0][1]
        np.savez(root/f'{run_prefix}.npz',held=held,valid=oof[held])
        print('pilot grouped holdout',len(held),100*f1_score(y[held],oof[held].argmax(1),average='macro'),flush=True)
    else:
        np.save(root/f'{run_prefix}-test.npy',np.mean(tests,0))
        print('full training posts',tr.text.nunique(),'test rows',len(te),flush=True)

if __name__=='__main__':
    main()
