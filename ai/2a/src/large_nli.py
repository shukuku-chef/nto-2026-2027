"""Fine-tune a compact XLM-R-large NLI model on post-grouped folds."""
import gc
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
from compact import restore
from augment import augment
import finetune as ft
root=Path(__file__).resolve().parent
weights=root/'large-weights'
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
tr,te=[pd.read_csv(root/'data'/f'{p}.csv',dtype=str) for p in ('train','test')]
n=len(tr);total=n+len(te)
df=pd.concat([tr,te],ignore_index=True);syn=augment(tr).reset_index(drop=True)
# Highlight changed details and retain the neighbouring wording.
def prepare(frame):
    aa,bb=ft.prepare(frame)
    return aa,bb
a,b=prepare(df);aa,bb=prepare(syn)
tokens=tok(a+aa,b+bb,truncation=True,max_length=216)
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
all_labels=np.concatenate([y,np.full(len(te),-1),pd.Categorical(syn.label,categories=classes).codes])
aliases={'contradiction':'contradicted','entailment':'supported','neutral':'not_stated'}
order=[next(i for i,name in cfg.id2label.items() if aliases.get(name.lower())==target) for target in classes]
dev='cuda' if torch.cuda.is_available() else 'cpu'
def model_for_fold():
    state=restore(weights/'large-int4.safetensors')
    with torch.device('meta'): m=AutoModelForSequenceClassification.from_config(cfg)
    missing,unknown=m.load_state_dict(state,strict=False,assign=True)
    assert not missing and all(k.endswith(('position_ids','token_type_ids')) or k.startswith('roberta.pooler.') for k in unknown),(missing,unknown)
    # Nonpersistent position and type buffers are initialized by each embedding module.
    for mod in m.modules():
        for name,buf in list(mod.named_buffers(recurse=False)):
            if buf.is_meta:
                if name=='position_ids':setattr(mod,name,torch.arange(buf.shape[-1]).expand(buf.shape))
                elif name=='token_type_ids':setattr(mod,name,torch.zeros(buf.shape,dtype=torch.long))
                else:raise ValueError(name)
    del state;gc.collect()
    if dev=='cuda':m.half()
    m.requires_grad_(False)
    for layer in m.roberta.encoder.layer[-8:]:layer.float().requires_grad_(True)
    m.classifier.float().requires_grad_(True)
    return m.to(dev)
def collate(ix):
    batch=tok.pad([{k:tokens[k][i] for k in tokens} for i in ix],return_tensors='pt',pad_to_multiple_of=8)
    return batch.to(dev),np.asarray(ix)
def predict(model,indices):
    model.eval();out=[]
    with torch.inference_mode():
        for batch,_ in DataLoader(indices,batch_size=int(os.environ.get('NTO_LARGE_EVAL_BATCH','14')),collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):logits=model(**batch).logits[:,order]
            out.append(logits.float().softmax(1).cpu().numpy())
    return np.vstack(out)
folds=StratifiedGroupKFold(3,shuffle=True,random_state=42)
oof=np.zeros((n,3));tests=[]
for fold,(fit,valid) in enumerate(folds.split(tr,y,tr.text)):
    ft.seed(42+fold);path=root/f'large-fold-{fold}.npz'
    if path.exists():
        blob=np.load(path);oof[valid]=blob['valid'];tests.append(blob['test']);continue
    model=model_for_fold()
    opt=torch.optim.AdamW([{'params':[p for p in model.roberta.parameters() if p.requires_grad],'lr':1.5e-5},{'params':model.classifier.parameters(),'lr':2.5e-5}],weight_decay=.01)
    extra=np.flatnonzero(syn.source.isin(fit))+total
    batch_size=int(os.environ.get('NTO_LARGE_BATCH','10'))
    accumulation=max(1,round(20/batch_size))
    loader=DataLoader(np.r_[fit,extra],batch_size=batch_size,shuffle=True,collate_fn=collate)
    steps=4*((len(loader)+accumulation-1)//accumulation)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min((i+1)/max(1,steps*.06),max(.12,(steps-i)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    val=[];test=[]
    for e in range(4):
        model.train();opt.zero_grad(set_to_none=True)
        for j,(batch,ix) in enumerate(loader):
            with torch.autocast(dev,enabled=dev=='cuda'):
                logits=model(**batch).logits[:,order]
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor(all_labels[ix],device=dev))
            scaler.scale(loss/accumulation).backward()
            if (j+1)%accumulation==0 or j==len(loader)-1:
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.)
                scaler.step(opt);scaler.update();sch.step();opt.zero_grad(set_to_none=True)
        v=predict(model,valid)
        print('large fold',fold,'epoch',e+1,'F1',f1_score(y[valid],v.argmax(1),average='macro'),flush=True)
        if e>=2:
            val.append(v);test.append(predict(model,np.arange(n,total)))
    v=np.mean(val,axis=0);t=np.mean(test,axis=0);oof[valid]=v;tests.append(t)
    np.savez(path,valid=v,test=t)
    del model,opt,scaler,sch;gc.collect();torch.cuda.empty_cache()
p=np.mean(tests,axis=0)
np.savez(root/'large-probs.npz',train=oof,test=p)
# Export the original training script's class order for its tree decoding pipeline.
np.savez(root/'large-nli-probs.npz',train=oof[:,[2,0,1]],test=p[:,[2,0,1]])
print('large NLI held macro-F1',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)
