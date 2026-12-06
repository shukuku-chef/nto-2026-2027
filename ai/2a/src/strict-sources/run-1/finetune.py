"""Fine-tune RuBERT with post-grouped folds and average their predictions."""
import os
from pathlib import Path
import re, json, random, time
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from safetensors.torch import load_file,save_file
from transformers import AutoConfig

root=Path(__file__).resolve().parent
backbone=os.getenv('NTO_ENCODER','rubert')
assert backbone in ('rubert','deberta')
prefix='bert' if backbone=='rubert' else 'deberta'
augmented=os.getenv('NTO_AUGMENT','0')=='1'
if augmented:prefix+='-cf'
src=root/('weights' if backbone=='rubert' else 'deberta-weights')
packed=src/('rubert-int8.safetensors' if backbone=='rubert' else 'deberta-int4.safetensors')
def pack():
    if packed.exists():return
    if backbone=='deberta':
        from compact import pack as pack_four
        pack_four(src/'model.safetensors',packed)
        return
    raw=load_file(str(src/'model.safetensors'))
    out={}
    for k,w in raw.items():
        if w.ndim==2 and w.is_floating_point():
            scale=w.abs().amax(dim=1,keepdim=True).clamp_min(1e-12)/127
            out[k]=(w/scale).round().clamp(-127,127).to(torch.int8)
            out[k+'.scale']=scale
        else:out[k]=w
    save_file(out,str(packed))

def init_model():
    state=load_file(str(packed)) if backbone=='rubert' else {}
    if '_retained_token_ids' in state:
        from prune import expand_rows
        state=expand_rows(state)
    restored={k:(v.float()*state[k+'.scale'] if k+'.scale' in state else v) for k,v in state.items() if not k.endswith('.scale')}
    if backbone=='deberta':
        from compact import restore
        restored=restore(packed)
    config=AutoConfig.from_pretrained(src,local_files_only=True)
    model=AutoModelForSequenceClassification.from_config(config)
    missing,extra=model.load_state_dict(restored,strict=False)
    assert not missing and all(k.endswith('position_ids') for k in extra),(missing,extra)
    return model.float()

def seed(n):
    if os.getenv('NTO_DETERMINISTIC')=='1':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
def norm(s):return re.sub(r'⟦[^⟧]+⟧','[MASK]',s)
def stem(s):return {w[:5] for w in re.findall(r'\w+',s.lower()) if len(w)>2}
def context(p,c):
    if len(p)<1200:return p
    q=stem(c)
    sentences=re.split(r'(?<=[.!?])\s+|\n+',p)
    indices=sorted(range(len(sentences)),key=lambda i:len(q&stem(sentences[i])),reverse=True)[:5]
    return ' '.join(sentences[i] for i in sorted(indices))
def prepare(df):
    second={}
    for post,g in df.groupby('text'):
        for i,c in g.claim.items():
            others=g.claim.drop(i)
            best=max(others,key=lambda b:SequenceMatcher(None,c,b,autojunk=False).ratio(),default='')
            m=SequenceMatcher(None,c.split(),best.split(),autojunk=False)
            diffs=[' '.join(c.split()[l:r]) for t,l,r,k,n in m.get_opcodes() if t!='equal']
            hint=' '.join(diffs) if best and m.ratio()>.55 else ''
            if backbone=='deberta' and hint:
                second[i]=norm(c)+' [SEP] '+norm(best)
            else:
                second[i]=norm(c)+(' [SEP] '+norm(hint) if hint else '')
    return [norm(context(r.text,r.claim)) for r in df.itertuples()],[second[i] for i in df.index]

def main():
    pack()
    train,test,sample=[pd.read_csv(root/'data'/f'{n}.csv',dtype=str) for n in ('train','test','sample_submission')]
    df=pd.concat([train,test],ignore_index=True)
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    a,b=prepare(df)
    synthetic=None
    if augmented:
        from augment import augment
        synthetic=augment(train).reset_index(drop=True)
        new_a,new_b=prepare(synthetic)
        a.extend(new_a);b.extend(new_b)
    tokens=tok(a,b,max_length=224,truncation='longest_first')
    classes=np.array(['supported','contradicted','not_stated'])
    y=np.array([list(classes).index(s) for s in train.label])
    fit_labels=y
    if augmented:
        fit_labels=np.concatenate((y,np.full(len(test),-1),[list(classes).index(s) for s in synthetic.label]))
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    def collate(ix):
        batch=tok.pad([{k:tokens[k][i] for k in tokens} for i in ix],return_tensors='pt',pad_to_multiple_of=8)
        return {k:v.to(dev) for k,v in batch.items()},np.array(ix)
    def evaluate(model,indices):
        model.eval()
        output=[]
        with torch.inference_mode():
            for batch,inds in DataLoader(indices,batch_size=32,collate_fn=collate):
                with torch.autocast(dev.type,enabled=dev.type=='cuda'): logits=model(**batch).logits
                output.append(logits.float().cpu().softmax(1).numpy())
        return np.concatenate(output)
    n=len(train);epochs=4
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text))
    oof=np.zeros((epochs,n,3));test_probs=[]
    for fold,(tr,va) in enumerate(folds):
        cache=root/f'{prefix}-fold-{fold}.npz'
        if cache.exists():
            d=np.load(cache);oof[:,va]=d['valid'];test_probs.append(d['test']);continue
        seed(42+fold)
        model=init_model().to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
        fit_rows=tr
        if augmented:
            extra=np.flatnonzero(synthetic.source.isin(tr).to_numpy())+len(df)
            fit_rows=np.concatenate((tr,extra))
        loader=DataLoader(fit_rows,batch_size=16,shuffle=True,collate_fn=collate)
        steps=len(loader)*epochs
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:min((t+1)/max(1,steps*.07),max(.1,(steps-t)/(steps*.93))))
        scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda')
        predictions=[]
        for epoch in range(epochs):
            model.train()
            for batch,inds in loader:
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type,enabled=dev.type=='cuda'):
                    loss=model(**batch,labels=torch.tensor(fit_labels[inds],device=dev)).loss
                scaler.scale(loss).backward();scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                scaler.step(opt);scaler.update();sched.step()
            oof[epoch,va]=evaluate(model,va)
            predictions.append(evaluate(model,np.arange(n,len(df))))
            print('fold',fold,'epoch',epoch+1,'F1',f1_score(y[va],oof[epoch,va].argmax(1),average='macro'),flush=True)
        from capture_weights import save_checkpoint
        save_checkpoint(model,f'compact-bert-fold-{fold}-epoch-4')
        np.savez(cache,valid=oof[:,va],test=predictions)
        test_probs.append(np.asarray(predictions))
        del model,opt,scaler,sched;torch.cuda.empty_cache()
    configs=[(0,1),(1,2),(2,3),(3,4),(1,4),(2,4)]
    metrics=[f1_score(y,oof[a:b].mean(0).argmax(1),average='macro') for a,b in configs]
    a,b=configs[np.argmax(metrics)]
    print('OOF percent',np.array(metrics)*100,'selected epochs',a+1,b,flush=True)
    pred=np.mean(test_probs,axis=0)[a:b].mean(0)
    np.savez(root/f'{prefix}-probs.npz',train=oof[a:b].mean(0),test=pred)
    out=test[['id']].assign(label=classes[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index()
    assert list(out)==list(sample) and out.id.is_unique and set(out.id)==set(test.id) and out.notna().all().all()
    out.to_csv(root/f'{prefix}.csv',index=False)
if __name__=='__main__':
    import fcntl
    with (root/f'.{prefix}-training.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Training for this encoder is already running')
        main()
