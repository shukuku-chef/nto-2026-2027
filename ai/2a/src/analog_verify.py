"""Condition an NLI verifier on a related labeled edit from another training post."""
import gc
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

import finetune as ft
from modern_verify import classes,collate,device,infer,initialize,tok,tr,te,y
from transfer_edits import spans

root=Path(__file__).resolve().parent
frame=pd.concat([tr,te],ignore_index=True)
names={'supported':'подтверждается','contradicted':'противоречит','not_stated':'нет сведений'}
def describe():
    features=['']*len(frame)
    views=[None]*len(frame)
    examples=['']*len(frame)
    for post,g in frame.groupby('text',sort=False):
        words={i:[w for w,_,_ in spans(c)] for i,c in g.claim.items()}
        sentences=[p for p in re.split(r'(?<=[.!?;])\s+|\n+',post) if p.strip()] or [post]
        stems=[ft.stem(p) for p in sentences]
        for i,c in g.claim.items():
            a=words[i]
            b=max((v for j,v in words.items() if i!=j),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            m=SequenceMatcher(None,a,b,autojunk=False)
            own=[];peer=[];context=[]
            if m.ratio()>=.45:
                for tag,l,h,u,v in m.get_opcodes():
                    if tag!='equal':
                        own.extend(a[l:h]);peer.extend(b[u:v]);context.extend(a[max(0,l-2):l]+a[h:h+2])
            changed=ft.stem(' '.join(own+peer))
            claim=ft.stem(c)
            best=sorted(range(len(sentences)),key=lambda j:len(stems[j]&claim)+2*len(stems[j]&changed),reverse=True)
            evidence=' '.join(sentences[k] for k in sorted(best[:3]))
            if own or peer:
                detail=' '.join(own)+' / '+' '.join(peer)
                features[i]=' '.join(['a'+v for v in own]*3+['b'+v for v in peer]*2+context)
            else:
                detail=''
                features[i]=' '.join(a)
            views[i]=(ft.norm(evidence),ft.norm(c+(' Варианты: '+detail if detail else '')))
            if i<len(tr):
                examples[i]=ft.norm(' '.join(sentences[best[0]].split()[:20])+' | '+' '.join(c.split()[:22])+' | '+names[tr.label[i]])
    return np.array(features,dtype=object),views,examples

features,views,examples=describe()
groups=pd.factorize(frame.text)[0]
def inputs(fit):
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,sublinear_tf=True,dtype=np.float32)
    reference=vectorizer.fit_transform(features[fit])
    analogy=['']*len(frame)
    for start in range(0,len(frame),96):
        ix=np.arange(start,min(start+96,len(frame)))
        scores=(vectorizer.transform(features[ix])@reference.T).toarray()
        scores[groups[ix,None]==groups[fit][None,:]]=-1
        local=np.argmax(scores,axis=1)
        for row,i in enumerate(ix):
            if scores[row,local[row]]>.26:
                analogy[i]=' Пример из обучения: '+examples[fit[local[row]]]
    # Preserve the real claim and the start of the source when appending an analogy.
    src,hyp=zip(*views)
    def encode(notes):
        inp=tok(src,[h+k for h,k in zip(hyp,notes)],max_length=288,truncation='longest_first')
        return [{k:v[i] for k,v in inp.items() if k!='token_type_ids'} for i in range(len(frame))]
    return encode(analogy),encode(['']*len(frame))
batch=int(os.getenv('NTO_ANALOG_BATCH','8'))
accum=max(1,12//batch)
folds=StratifiedGroupKFold(3,shuffle=True,random_state=42)
oof=np.zeros((len(tr),3));tests=[]
for fold,(fit,held) in enumerate(folds.split(tr,y,tr.text)):
    cache=root/f'analog-fold-{fold}.npz'
    if cache.exists():
        result=np.load(cache);oof[held]=result['valid'];tests.append(result['test']);continue
    ft.seed(5542+fold)
    rng=np.random.default_rng(5542+fold)
    notes,plain=inputs(fit)
    net=initialize().float()
    opt=torch.optim.AdamW(net.parameters(),lr=1.7e-5,weight_decay=.015)
    batches=(len(fit)+batch-1)//batch
    total=5*((batches+accum-1)//accum)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,total*.06),max(.1,(total-k)/(.94*total))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    predictions=[];test_predictions=[]
    for epoch in range(5):
        training=[(plain[i] if rng.random()<.25 else notes[i],int(y[i])) for i in fit]
        net.train();opt.zero_grad(set_to_none=True)
        for step,(x,lab) in enumerate(DataLoader(training,batch_size=batch,shuffle=True,collate_fn=collate)):
            with torch.autocast(device,enabled=device=='cuda'):
                loss=torch.nn.functional.cross_entropy(net(**x).logits,lab,label_smoothing=.02)
            scaler.scale(loss/accum).backward()
            if (step+1)%accum==0 or step+1==batches:
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1)
                prev=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=prev:sch.step()
        v=infer(net,[notes[i] for i in held])
        print('analog',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:
            predictions.append(.8*v+.2*infer(net,[plain[i] for i in held]))
            test_predictions.append(.8*infer(net,notes[len(tr):])+.2*infer(net,plain[len(tr):]))
    oof[held]=np.mean(predictions,axis=0);p=np.mean(test_predictions,axis=0);tests.append(p)
    np.savez(cache,valid=oof[held],test=p)
    del net,opt,sch,scaler,notes,plain
    gc.collect();torch.cuda.empty_cache()
np.savez(root/'analog-probs.npz',train=oof,test=np.mean(tests,axis=0))
print('Analog grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)
