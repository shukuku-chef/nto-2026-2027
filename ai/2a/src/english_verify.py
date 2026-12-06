"""Verify offline English translations with a model pretrained on NLI and fact verification."""
from pathlib import Path
from difflib import SequenceMatcher
import gc,re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
from compact import restore
from augment import augment
from quantity_features import parse
import finetune as ft
root=Path(__file__).resolve().parent;weights=root/'english-weights'
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
original=pd.concat([tr,te],ignore_index=True);translated=pd.read_csv(root/'translated.csv')
assert translated.id.tolist()==original.id.tolist() and translated[['text','claim']].notna().all().all()
for field in ('claim','text'):
    latin=translated[field].str.count('[A-Za-z]').sum()
    russian=translated[field].str.count('[А-Яа-яЁё]').sum()
    proportion=latin/max(1,latin+russian)
    print('English character share',field,proportion,flush=True)
    if proportion<.75:raise ValueError('Insufficient English translation coverage')
translated['label']=original.label
n=len(tr);classes=['supported','contradicted','not_stated'];y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True);dev='cuda' if torch.cuda.is_available() else 'cpu'
def initialize():
    cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
    m=AutoModelForSequenceClassification.from_config(cfg);state=restore(weights/'english-int4.safetensors')
    missing,extra=m.load_state_dict(state,strict=False)
    assert not missing and all(k.endswith(('position_ids','token_type_ids')) for k in extra),(missing,extra)
    del state;gc.collect()
    m.deberta.embeddings.word_embeddings.weight.requires_grad_(False)
    return m.to(device=dev,dtype=torch.float32)
def quantities(text,limit):
    _,atoms=parse(text)
    result=[]
    for atom in sorted(atoms,key=lambda a:(a.kind=='number',a.start)):
        if atom.kind=='date':
            month,day=divmod(int(atom.value),32);tag=f'month {month} day {day}'
        elif atom.kind=='time':
            hour,minute=divmod(int(atom.value),60);tag=f'{hour:02d}:{minute:02d}'
        elif atom.kind in {'duration','distance','year'} or atom.unit or re.search(r'\d',text[atom.start:atom.end]):
            tag=f'{atom.value:g} {atom.unit}'.strip()
        else:continue
        if atom.role:tag=atom.role+' '+tag
        if tag not in result:result.append(tag)
        if len(result)>=limit:break
    return ', '.join(result)
def encode(frame,groups,russian=None):
    rows={};plain={}
    for _,g in frame.groupby(groups,sort=False):
        words={i:c.lower().split() for i,c in g.claim.items()}
        for i,row in g.iterrows():
            c=row.claim;a=words[i];b=max((t for j,t in words.items() if j!=i),key=lambda w:SequenceMatcher(None,a,w,autojunk=False).ratio(),default=[])
            seq=SequenceMatcher(None,a,b,autojunk=False);left=[];right=[]
            if seq.ratio()>.42:
                for op,l,h,k,z in seq.get_opcodes():
                    if op!='equal':left+=a[l:h];right+=b[k:z]
            cue=' Detail: '+' '.join(left)+'. Alternative: '+' '.join(right)+'.' if left or right else ''
            parts=re.split(r'(?<=[.!?])\s+|\n+',row.text)
            q=ft.stem(c+' '+' '.join(right));order=sorted(range(len(parts)),key=lambda k:len(q&ft.stem(parts[k])),reverse=True)
            evidence=' '.join(parts[k] for k in sorted(order[:4]))
            plain[i]=(evidence,c)
            source_figures=claim_figures=''
            if russian is not None:
                rc=russian.claim[i];claim_figures=quantities(rc,5)
                if claim_figures:source_figures=quantities(ft.context(russian.text[i],rc),8)
            premise=('Original figures: '+source_figures+'. ' if source_figures else '')+evidence
            hypothesis=c+cue+(' Original figures: '+claim_figures+'.' if claim_figures else '')
            rows[i]=(premise,hypothesis)
    def tokenize(values):
        data=[values[i] for i in frame.index]
        t=tok([x[0] for x in data],[x[1] for x in data],truncation=True,max_length=236)
        return [{k:v[i] for k,v in t.items()} for i in range(len(data))]
    return tokenize(rows),tokenize(plain)
def collate(rows):
    docs,labels=zip(*rows)
    return tok.pad(docs,return_tensors='pt',pad_to_multiple_of=8).to(dev),torch.tensor(labels,device=dev)
def infer(net,docs,raw=False):
    out=[];net.eval()
    with torch.inference_mode():
        for x,_ in DataLoader([(d,0) for d in docs],batch_size=20,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):z=net(**x).logits[:,[0,2,1]]
            z=z.float();out.append((z if raw else z.softmax(1)).cpu().numpy())
    return np.concatenate(out)
def main():
    rows,plain=encode(translated,original.text,russian=original)
    oof=np.zeros((n,3));tests=[]
    for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
        ft.seed(2042+fold);cache=root/f'english-fold-{fold}.npz'
        if cache.exists():
            z=np.load(cache);oof[held]=z['valid'];tests.append(z['test']);continue
        syn=augment(translated.iloc[fit]).reset_index(drop=True)
        extra,_=encode(syn,syn.text);sy=pd.Categorical(syn.label,categories=classes).codes.astype(int)
        net=initialize()
        if not (root/'english-nli.npy').exists():
            frozen=infer(net,plain,raw=True);np.save(root/'english-nli.npy',frozen)
            print('English frozen F1',f1_score(y,frozen[:n].argmax(1),average='macro'),flush=True)
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1.15e-5,weight_decay=.01)
        steps=4*((len(fit)+len(extra)+11)//12)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,steps*.07),max(.1,(steps-k)/(.93*steps))))
        scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda');rng=np.random.default_rng(2042+fold);vv=[];tt=[]
        for e in range(4):
            data=[(plain[i] if rng.random()<.3 else rows[i],int(y[i])) for i in fit]+list(zip(extra,sy))
            net.train()
            for x,lab in DataLoader(data,batch_size=12,shuffle=True,collate_fn=collate):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev,enabled=dev=='cuda'):loss=torch.nn.functional.cross_entropy(net(**x).logits[:,[0,2,1]],lab,label_smoothing=.02)
                scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                sc=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=sc:sched.step()
            v=infer(net,[rows[i] for i in held])
            print('English fold',fold,'epoch',e+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
            if e>=2:
                vv.append(.75*v+.25*infer(net,[plain[i] for i in held]))
                tt.append(.75*infer(net,rows[n:])+.25*infer(net,plain[n:]))
        v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(cache,valid=v,test=t)
        del net,opt,sched,scaler;gc.collect();torch.cuda.empty_cache()
    np.savez(root/'english-probs.npz',train=oof,test=np.mean(tests,0))
    print('English OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

if __name__=='__main__':
    import fcntl
    with (root/'.english-training.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (root/'english-probs.npz').exists():main()
