"""Verify Russian claims with a compact causal reader and post-grouped validation."""
from pathlib import Path
import gc,os
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoConfig,AutoTokenizer,Qwen3Model
from safetensors.torch import save_file
from qwen_compact import restore
import finetune as ft
from augment import augment

root=Path(__file__).resolve().parent;weights=root/'qwen-weights'
args_batch=int(os.getenv('NTO_QWEN_BATCH','6'))
accum=max(1,round(18/args_batch))
tr,te=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str) for s in ('train','test')]
n=len(tr);total=n+len(te)
classes=np.array(['supported','contradicted','not_stated'])
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
tok.padding_side='right';tok.pad_token=tok.eos_token
dev='cuda' if torch.cuda.is_available() else 'cpu'
start=tok.encode('Проверь утверждение по сообщению. A — подтверждено, B — противоречит сообщению, C — в сообщении не сказано.\nСообщение: ',add_special_tokens=False)
split=tok.encode('\nУтверждение: ',add_special_tokens=False)
end=tok.encode('\nВерная буква:',add_special_tokens=False)
letters=[tok.encode(x,add_special_tokens=False)[-1] for x in ['A','B','C']]
def encode(data):
    result=[]
    for r in data.itertuples():
        # Long sources retain the sentences most relevant to this individual claim.
        a=tok.encode(ft.norm(ft.context(r.text,r.claim)),add_special_tokens=False)
        b=tok.encode(ft.norm(r.claim),add_special_tokens=False)[:85]
        budget=300-len(start)-len(split)-len(b)-len(end)
        if len(a)>budget:a=a[:budget*2//3]+a[-(budget-budget*2//3):]
        result.append(start+a+split+b+end)
    return result
orig=encode(pd.concat([tr,te],ignore_index=True))
def collate(rows):
    text,ix=zip(*rows)
    pad=tok.pad({'input_ids':list(text)},return_tensors='pt',pad_to_multiple_of=8).to(dev)
    return pad,np.asarray(ix)
class LowRank(nn.Module):
    def __init__(self,base,rank=16):
        super().__init__()
        self.base=base
        self.down=nn.Linear(base.in_features,rank,bias=False)
        self.up=nn.Linear(rank,base.out_features,bias=False)
        self.drop=nn.Dropout(.05)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        delta=self.up(self.down(self.drop(x).float()))
        return self.base(x)+2*delta.to(x.dtype)

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
        cfg.use_cache=False
        # Empty construction avoids a second live copy of all pretrained matrices.
        with torch.device('meta'):encoder=Qwen3Model(cfg)
        state=restore(weights);missing,extra=encoder.load_state_dict(state,strict=False,assign=True)
        assert not missing and not extra,(missing,extra)
        for m in encoder.modules():
            if hasattr(m,'inv_freq') and m.inv_freq.is_meta:
                from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
                rotary=Qwen3RotaryEmbedding(config=cfg)
                m.register_buffer('inv_freq',rotary.inv_freq,persistent=False)
                m.original_inv_freq=rotary.inv_freq.clone()
        del state;gc.collect()
        self.out=nn.Linear(cfg.hidden_size,3,bias=True)
        with torch.no_grad():
            self.out.weight.copy_(encoder.embed_tokens.weight[letters].float());self.out.bias.zero_()
        encoder.requires_grad_(False)
        names={'q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj'}
        for parent in list(encoder.modules()):
            for name,module in list(parent.named_children()):
                if name in names and isinstance(module,nn.Linear):
                    setattr(parent,name,LowRank(module))
        self.core=encoder
    def forward(self,inputs):
        z=self.core(**inputs,use_cache=False).last_hidden_state
        last=inputs.attention_mask.sum(1)-1
        return self.out(z[torch.arange(len(z),device=z.device),last].float())
def predict(model,ix):
    model.eval();out=[]
    with torch.inference_mode():
        for b,_ in DataLoader([(orig[i],i) for i in ix],batch_size=args_batch*2,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):v=model(b)
            out.append(v.float().softmax(1).cpu().numpy())
    return np.vstack(out)
folds=StratifiedGroupKFold(3,shuffle=True,random_state=42)
oof=np.zeros((n,3));tests=[]
for fold,(fit,held) in enumerate(folds.split(tr,y,tr.text)):
    ft.seed(942+fold);path=root/f'qwen-nli-fold-{fold}.npz'
    if path.exists():
        d=np.load(path);oof[held]=d['valid'];tests.append(d['test']);continue
    synth=augment(tr.iloc[fit]).reset_index(drop=True);syn=encode(synth)
    labels=np.r_[y,np.full(len(te),-1),pd.Categorical(synth.label,categories=classes).codes].astype(int)
    data=[(orig[i],i) for i in fit]+[(x,total+k) for k,x in enumerate(syn)]
    loader=DataLoader(data,batch_size=args_batch,collate_fn=collate,shuffle=True)
    model=Classifier().to(dev)
    opt=torch.optim.AdamW([{'params':[p for p in model.core.parameters() if p.requires_grad],'lr':1.0e-4},{'params':model.out.parameters(),'lr':5e-5}],weight_decay=.005)
    epochs=4;steps=epochs*((len(loader)+accum-1)//accum)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,steps*.06),max(.12,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    vv=[];tt=[]
    for epoch in range(epochs):
        model.train();opt.zero_grad(set_to_none=True)
        for k,(b,ix) in enumerate(loader):
            target=torch.as_tensor(labels[ix],device=dev)
            with torch.autocast(dev,enabled=dev=='cuda'):
                loss=nn.functional.cross_entropy(model(b),target,label_smoothing=.015)
            scaler.scale(loss/accum).backward()
            if (k+1)%accum==0 or k+1==len(loader):
                scaler.unscale_(opt);nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=scale:sched.step()
        v=predict(model,held);print('Qwen fold',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=2:
            vv.append(v);tt.append(predict(model,np.arange(n,total)))
            params={name:p.detach().half().cpu().contiguous() for name,p in model.named_parameters() if p.requires_grad}
            save_file(params,str(root/f'qwen-nli-adapter-{fold}-{epoch+1}.safetensors'))
    v=np.mean(vv,0);t=np.mean(tt,0);np.savez(path,valid=v,test=t);oof[held]=v;tests.append(t)
    del model,opt,scaler,sched;gc.collect();torch.cuda.empty_cache()
np.savez(root/'qwen-nli-probs.npz',train=oof,test=np.mean(tests,0))
print('Qwen NLI grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)
