"""Score competing factual details by their conditional probability as answers to the same question."""
from pathlib import Path
from difflib import SequenceMatcher
import gc
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput
from sklearn.model_selection import StratifiedGroupKFold
from reader_score import initialize,normalize
from transfer_edits import spans
from augment import augment
import finetune as ft
root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr)
y=pd.Categorical(tr.label,categories=['supported','contradicted','not_stated']).codes.astype(int)
tok=AutoTokenizer.from_pretrained(root/'reader-weights',local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
def prepare(frame):
    edges=[];items=[]
    for source,g in frame.groupby('text',sort=False):
        ids=g.index.to_list();words={i:[t[0] for t in spans(c)] for i,c in g.claim.items()}
        for pos,i in enumerate(ids):
            for j in ids[:pos]:
                a,b=words[i],words[j];m=SequenceMatcher(None,a,b,autojunk=False)
                if m.ratio()<.4:continue
                common=[];left=[];right=[]
                for op,l,h,k,z in m.get_opcodes():
                    if op=='equal':common.extend(a[l:h])
                    else:common.append('___');left.extend(a[l:h]);right.extend(b[k:z])
                if not left or not right:
                    # A deletion competes with the corresponding full proposition.
                    answer_a,answer_b=g.claim[i],g.claim[j]
                    question='Какое утверждение соответствует тексту?'
                else:
                    answer_a,answer_b=' '.join(left),' '.join(right)
                    question='Какими словами нужно заполнить пропуск в утверждении «'+' '.join(common)+'»?'
                doc=normalize(ft.context(source,g.claim[i]+' '+g.claim[j]))
                q=tok.encode(' Вопрос: '+normalize(question),add_special_tokens=True)[:86]
                body=tok.encode('comprehend | '+doc,add_special_tokens=False)
                inp=body[:224-len(q)]+q
                answers=[tok.encode(normalize(v),add_special_tokens=True)[:44] for v in (answer_a,answer_b)]
                items.append((inp,*answers));edges.append((i,j))
    return np.array(edges,dtype=int),items
def collate(rows):
    samples,labels=zip(*rows)
    source=tok.pad({'input_ids':[s[0] for s in samples]},return_tensors='pt').to(device)
    answer=tok.pad({'input_ids':[s[k] for k in (1,2) for s in samples]},return_tensors='pt').to(device)
    return source,answer,torch.tensor(labels,device=device)
def margins(net,source,answer):
    hidden=net.encoder(**source).last_hidden_state
    labels=answer.input_ids.masked_fill(~answer.attention_mask.bool(),-100)
    dec=net._shift_right(labels)
    z=net(encoder_outputs=BaseModelOutput(last_hidden_state=hidden.repeat(2,1,1)),attention_mask=source.attention_mask.repeat(2,1),decoder_input_ids=dec,use_cache=False).logits.float()
    logp=z.log_softmax(-1).gather(-1,answer.input_ids.unsqueeze(-1)).squeeze(-1)
    rank=(logp*answer.attention_mask).sum(1)/answer.attention_mask.sum(1).clamp_min(1).pow(.8)
    a,b=rank.chunk(2)
    return a-b,a,b
def infer(net,items):
    result=[];net.eval()
    with torch.inference_mode():
        for source,answer,_ in DataLoader([(v,0) for v in items],batch_size=10,collate_fn=collate):
            result.append(margins(net,source,answer)[0].cpu().numpy())
    res=np.concatenate(result)
    if not np.isfinite(res).all():raise ArithmeticError('Invalid factual-choice scores')
    return res
edges,items=prepare(df)
def directions(labels,es):
    a,b=labels[es[:,0]],labels[es[:,1]]
    return np.where(((a==0)&(b==1))|((a==1)&(b==0)),(a==0).astype(int),-1)
lab=directions(np.r_[y,np.full(len(te),-1)],edges)
test_ids=np.flatnonzero(edges[:,0]>=n);oof=np.zeros(len(edges));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    ft.seed(4242+fold);cache=root/f't5-choice-fold-{fold}.npz';hid=np.flatnonzero(np.isin(edges[:,0],held))
    if cache.exists():
        data=np.load(cache);oof[hid]=data['valid'];tests.append(data['test']);continue
    fit_ids=np.flatnonzero(np.isin(edges[:,0],fit)&(lab>=0))
    train=[(items[k],int(lab[k])) for k in fit_ids]
    syn=augment(tr.iloc[fit]).reset_index(drop=True)
    es,ss=prepare(syn);sy=pd.Categorical(syn.label,categories=['supported','contradicted','not_stated']).codes
    sl=directions(sy,es)
    train.extend((ss[k],int(v)) for k,v in enumerate(sl) if v>=0)
    model=initialize().float()
    for name,p in model.named_parameters():
        block=int(name.split('.block.')[1].split('.')[0]) if '.block.' in name else -1
        p.requires_grad_(block>=7 or 'final_layer_norm' in name)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2.5e-5,weight_decay=.01)
    loader=DataLoader(train,batch_size=6,shuffle=True,collate_fn=collate)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.05*len(loader)*4),max(.1,(4*len(loader)-k)/max(1,3.8*len(loader)))))
    known=hid[lab[hid]>=0]
    for epoch in range(4):
        model.train()
        for source,answer,label in loader:
            opt.zero_grad(set_to_none=True)
            score,a,b=margins(model,source,answer)
            positive=torch.where(label.bool(),a,b)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(score,label.float()*.98+.01)-.018*positive.mean()
            if not torch.isfinite(loss):raise ArithmeticError('Invalid choice loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();sched.step()
        pv=infer(model,[items[k] for k in known])
        print('t5 choice',fold,'epoch',epoch+1,'direction',np.mean((pv>0)==lab[known]),flush=True)
    v=infer(model,[items[k] for k in hid]);t=infer(model,[items[k] for k in test_ids]);oof[hid]=v;tests.append(t);np.savez(cache,valid=v,test=t)
    del model,opt,sched;gc.collect();torch.cuda.empty_cache()
oof[test_ids]=np.mean(tests,0)
np.savez(root/'t5-choice-scores.npz',edges=edges,logits=oof)
print('T5 choice finished',len(edges),flush=True)
