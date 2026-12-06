"""Five-fold subword convolutional classifier trained only on official Datanto reviews."""
import hashlib
import json
import os
import re
import sys
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F

MAX_WORDS = 112
BUCKETS = 16384
CHECKPOINTS = (6, 12, 18)
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()


@lru_cache(maxsize=200000)
def split_word(w):
    pieces = [w, w[:3], w[:5], w[-3:], w[-4:], w[:2]+w[-2:]]
    return [1 + zlib.crc32((str(k)+p).encode()) % BUCKETS for k,p in enumerate(pieces)]


def encode(text):
    words = re.findall(r"[а-яёa-z]+|\d+|[^\w\s]", text.lower().replace(r"\n"," "))
    words = words or ["_"]
    if len(words)>MAX_WORDS:
        words=words[:64]+words[-(MAX_WORDS-64):]
    array=np.zeros((MAX_WORDS,6),np.int32)
    array[:len(words)]=[split_word(w) for w in words]
    return array


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(BUCKETS+1,72,padding_idx=0)
        self.position=nn.Embedding(MAX_WORDS,72)
        self.convs=nn.ModuleList(nn.Conv1d(72,64,k,padding=k//2) for k in (1,3,5))
        self.key=nn.Linear(192,6)
        self.attention=nn.Linear(192,6)
        self.summary=nn.Sequential(nn.LayerNorm(384),nn.Dropout(.3),nn.Linear(384,6))
        self.dropout=nn.Dropout(.18)

    def forward(self,tokens):
        valid=tokens[:,:,0]!=0
        x=self.embedding(tokens).mean(2)
        pos=torch.arange(tokens.shape[1],device=x.device)
        x=self.dropout(x+.07*self.position(pos)[None])*valid.unsqueeze(-1)
        x=torch.cat([F.gelu(layer(x.transpose(1,2))) for layer in self.convs],dim=1).transpose(1,2)
        avg=(x*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        peak=x.masked_fill(~valid.unsqueeze(-1),-100).amax(1)
        att=self.attention(x).masked_fill(~valid.unsqueeze(-1),-100).softmax(1)
        return self.summary(torch.cat([avg,peak],dim=1))+(att*self.key(x)).sum(1)


def train():
    paths = list(Path('/kaggle/input').rglob('train.csv')) if Path('/kaggle/input').exists() else []
    if not paths:
        paths=[Path(__file__).resolve().parents[1]/'data/task10/train.csv']
    path=next(p.parent for p in paths if hashlib.sha256(p.read_bytes()).hexdigest()=='3d63e4341d7b3d915684a6b38b2f6a6dfe9fdb4b0463a7df9e3591d473d47e04')
    assert hashlib.sha256((path/'test.csv').read_bytes()).hexdigest()=='3c37a78d83a2f9b602a19eb46fc69953a48c44b643fbca375f21cb98c1d20386'
    tr=pd.read_csv(path/'train.csv');te=pd.read_csv(path/'test.csv')
    use_cuda=torch.cuda.is_available()
    device='cuda' if use_cuda else 'cpu'
    torch.set_num_threads(2)
    print('Device:',torch.cuda.get_device_name(0) if use_cuda else 'CPU',flush=True)
    features=torch.as_tensor(np.stack([encode(v) for v in pd.concat([tr.text,te.text])]),device=device)
    labels=torch.as_tensor(tr.topic.values,device=device)
    oof=np.zeros((len(tr),6));test=np.zeros((len(te),6));fold_scores=[]
    for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(tr,tr.topic)):
        seed=5021+fold
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        model=Evidence().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=CHECKPOINTS[-1],eta_min=.00025)
        snapshots=[]
        for epoch in range(1,CHECKPOINTS[-1]+1):
            model.train()
            for batch in np.array_split(rng.permutation(a),int(np.ceil(len(a)/64))):
                pred=model(features[batch]);loss=F.cross_entropy(pred,labels[batch],label_smoothing=.04)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            schedule.step()
            if epoch in CHECKPOINTS:
                model.eval()
                ids=np.r_[b,np.arange(len(tr),len(tr)+len(te))]
                with torch.inference_mode():
                    p=np.concatenate([model(features[part]).softmax(1).cpu().numpy() for part in np.array_split(ids,int(np.ceil(len(ids)/96)))])
                snapshots.append(p)
                print('fold',fold,'epoch',epoch,'accuracy',float((p[:len(b)].argmax(1)==tr.topic.values[b]).mean()),flush=True)
        mean=np.mean(snapshots,axis=0)
        oof[b]=mean[:len(b)];test+=mean[len(b):]/5
        fold_scores.append(float((oof[b].argmax(1)==tr.topic.values[b]).mean()))
        torch.save(model.state_dict(),OUT/f'evidence_fold{fold}.pt')
    np.savez_compressed(OUT/'evidence.npz',oof=oof,test=test,train_ids=tr.id.values,test_ids=te.id.values)
    metrics={'fold_accuracy':fold_scores,'oof_accuracy':float((oof.argmax(1)==tr.topic.values).mean()),'torch':str(torch.__version__),'cuda':str(torch.version.cuda),'numpy':np.__version__,'pandas':pd.__version__,'python':sys.version}
    (OUT/'evidence_metrics.json').write_text(json.dumps(metrics,indent=2))
    print(metrics,flush=True)


if __name__=='__main__':
    train()
