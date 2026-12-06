"""Learn which of two competing edits fills the missing detail, allowing neither direction."""
from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
import gc
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer
import finetune as ft
from transfer_edits import spans,synthetic_pairs
root=Path(__file__).resolve().parent
train,test=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str) for s in ('train','test')]
df=pd.concat([train,test],ignore_index=True);n=len(train)
classes=['supported','contradicted','not_stated'];y=pd.Categorical(train.label,categories=classes).codes
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def question(a,b):
    wa,wb=spans(a),spans(b);ta=[v[0] for v in wa];tb=[v[0] for v in wb]
    match=SequenceMatcher(None,ta,tb,autojunk=False)
    template=[];left=[];right=[]
    for op,l,r,k,m in match.get_opcodes():
        if op=='equal':template.extend(ta[l:r])
        else:
            template.append('[MASK]')
            left.append(' '.join(ta[l:r]) or '∅');right.append(' '.join(tb[k:m]) or '∅')
    first=' / '.join(left);second=' / '.join(right)
    # Conditional comparison uses the same masked proposition under both orderings.
    common=ft.norm(' '.join(template))
    return match.ratio(),[common+' [SEP] А: '+ft.norm(u)+' [SEP] Б: '+ft.norm(v) for u,v in [(first,second),(second,first)]]
def make_inputs(pairs):
    p=[];q=[]
    for post,a,b in pairs:
        _,views=question(a,b)
        p.extend([ft.norm(ft.context(post,a+' '+b))]*2);q.extend(views)
    z=tok(p,q,max_length=248,truncation=True)
    return [{k:v[i] for k,v in z.items()} for i in range(len(q))]
edges=[];texts=[]
for post,g in df.groupby('text',sort=False):
    ix=g.index.tolist()
    for pos,i in enumerate(ix):
        for j in ix[:pos]:
            a,b=df.claim[i],df.claim[j]
            ratio,_=question(a,b)
            if ratio<.40:continue
            edges.append((i,j));texts.append((post,a,b))
edges=np.array(edges)
base=make_inputs(texts)
def truth(a,b):
    if (a,b)==('supported','contradicted'):return 0
    if (a,b)==('contradicted','supported'):return 1
    return 2
labels=np.array([truth(df.label[i],df.label[j]) for i,j in edges])
def collate(rows):
    seq,targets=zip(*rows)
    return tok.pad(seq,return_tensors='pt',pad_to_multiple_of=8).to(dev),torch.tensor(targets,device=dev)
def infer(net,e):
    rows=[(base[2*k+offset],0) for k in e for offset in (0,1)]
    values=[];net.eval()
    with torch.inference_mode():
        for b,_ in DataLoader(rows,batch_size=24,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):p=net(**b).logits
            values.append(p.float().cpu().numpy())
    z=np.concatenate(values).reshape(-1,2,3)
    return (z[:,0]+z[:,1][:,[1,0,2]])/2
test_edges=np.flatnonzero(edges[:,0]>=n);out=np.zeros((len(edges),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text)):
    ft.seed(742+fold);rng=np.random.default_rng(742+fold)
    path=root/f'cloze-fold-{fold}.npz';valid=np.flatnonzero(np.isin(edges[:,0],held))
    if path.exists():
        blob=np.load(path);out[valid]=blob['valid'];tests.append(blob['test']);continue
    true_edges=np.flatnonzero(np.isin(edges[:,0],fit))
    real=[(base[2*k+t],(1-labels[k] if labels[k]<2 and t else labels[k])) for k in true_edges for t in (0,1)]
    syn=synthetic_pairs(train.iloc[fit])
    additions=[];targets=[]
    for (source,post),g in syn.groupby(['source','text'],sort=False):
        if post==train.text.iloc[source]:
            aa=train.claim.iloc[source];choices=[q for q in g.loc[g.label=='contradicted','claim'] if q!=aa]
            for b in choices[:2]:additions.append((post,aa,b));targets.extend([0,1])
        else:
            for a in g.loc[g.label=='supported','claim'].iloc[:1]:
                for b in g.loc[g.label=='contradicted','claim'].iloc[:1]:
                    additions.append((post,a,b));targets.extend([0,1])
    synthetic=list(zip(make_inputs(additions),targets))
    net=ft.init_model().to(dev)
    # The three outcomes differ from the original NLI head.
    nn.init.normal_(net.classifier.weight,std=.02);nn.init.zeros_(net.classifier.bias)
    opt=torch.optim.AdamW([{'params':net.bert.parameters(),'lr':1.8e-5},{'params':net.classifier.parameters(),'lr':5e-5}],weight_decay=.01)
    ratios=[.9,.6,.3,.1];steps=sum((len(real)+min(len(synthetic),int(len(real)*w))+15)//16 for w in ratios)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.05*steps),max(.1,(steps-k)/(.95*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda');vv=[];tt=[]
    for epoch,ratio in enumerate(ratios):
        extra=rng.choice(len(synthetic),min(len(synthetic),int(ratio*len(real))),replace=False)
        net.train()
        for b,t in DataLoader(real+[synthetic[i] for i in extra],batch_size=16,shuffle=True,collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,enabled=dev=='cuda'):loss=nn.functional.cross_entropy(net(**b).logits,t,label_smoothing=.02)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sched.step()
        v=infer(net,valid)
        mask=labels[valid]<2
        print('cloze fold',fold,'epoch',epoch+1,'pair accuracy',np.mean(v.argmax(1)==labels[valid]),'direction',np.mean(v[mask,:2].argmax(1)==labels[valid][mask]),flush=True)
        if epoch>=2:vv.append(v);tt.append(infer(net,test_edges))
    v=np.mean(vv,0);t=np.mean(tt,0);np.savez(path,valid=v,test=t);out[valid]=v;tests.append(t)
    del opt,net,scaler,sched;gc.collect();torch.cuda.empty_cache()
out[test_edges]=np.mean(tests,0)
np.savez(root/'cloze-scores.npz',edges=edges,logits=out)
print('cloze finished',len(edges),flush=True)
