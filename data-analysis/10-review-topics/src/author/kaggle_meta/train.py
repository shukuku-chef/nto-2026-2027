"""Class-shared expert fusion with stochastic expert temperatures and gate dropout."""
import os
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from threadpoolctl import threadpool_limits

class Fusion(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(4*experts+8,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.25),
                                  nn.Linear(48,24),nn.GELU(),nn.Dropout(.15),nn.Linear(24,1))
        self.prior=nn.Parameter(torch.zeros(6))
        self.common=nn.Parameter(torch.zeros(experts))
        self.identity=nn.Parameter(torch.eye(6))
        self.context=nn.Sequential(nn.Linear(1024,16),nn.LayerNorm(16),nn.Tanh(),nn.Dropout(.6),nn.Linear(16,6))
        nn.init.zeros_(self.hidden[-1].weight);nn.init.zeros_(self.hidden[-1].bias)
        nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
    def forward(self,logs,emb,meta):
        if self.training:
            # Replicate single-checkpoint versus averaged-fold confidence variation.
            temperature=torch.exp(torch.randn_like(logs[:,:,:1])*.12)
            logs=torch.log_softmax(logs*temperature,dim=-1)
        centered=logs-logs.mean(-1,keepdim=True)
        gap=logs-logs.amax(-1,keepdim=True)
        pp=logs.softmax(-1)
        ent=-(pp*pp.clamp_min(1e-8).log()).sum(-1,keepdim=True).expand_as(logs)
        feat=torch.cat((centered/4,gap/4,pp,ent),dim=1).transpose(1,2)
        feat=torch.cat([feat,self.identity.expand(len(logs),-1,-1),meta[:,None].expand(-1,6,-1)],dim=-1)
        baseline=(centered*self.common.softmax(0)[None,:,None]).sum(1)
        return baseline+self.prior+self.hidden(feat).squeeze(-1)+.2*self.context(emb)


def main():
    torch.set_num_threads(2); gpu=torch.device(os.environ.get('AD_FUSION_DEVICE','cuda'))
    root=Path(os.environ.get('AD_FUSION_DATA','/kaggle/input'))
    train_path=next(p for p in root.rglob('train.csv') if hashlib.sha256(p.read_bytes()).hexdigest()=='3d63e4341d7b3d915684a6b38b2f6a6dfe9fdb4b0463a7df9e3591d473d47e04')
    tr=pd.read_csv(train_path);te=pd.read_csv(train_path.with_name('test.csv'));n=len(tr)
    frame=pd.concat([tr,te]);y=tr.topic.to_numpy()
    cache_path=os.environ.get('AD_FUSION_CACHE')
    z=np.load(Path(cache_path) if cache_path else next(root.rglob('ad_features.npz')));assert np.array_equal(z['ids'],frame.id)
    raw=z['expert'];expert=torch.from_numpy(raw).to(gpu)
    em=torch.tensor(z['emb'].astype('float32'),device=gpu)
    context=torch.tensor(np.stack([(frame.rating.to_numpy()-3)/2,(np.log1p(frame.text.str.len())-5)/2],axis=1),device=gpu,dtype=torch.float32)
    target=torch.tensor(y,device=gpu);old=raw[:,:8].astype('float64').reshape(len(raw),-1)
    splits={str(seed):list(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)) for seed in (0,7351,1951)}
    splits['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={};out=Path(os.environ.get('AD_FUSION_OUT','/kaggle/working'));out.mkdir(parents=True,exist_ok=True);all_tests=[]
    for run,(name,folds) in enumerate(splits.items()):
        oof=np.empty((n,6));ref=np.empty((n,6))
        for fold,(a,b) in enumerate(folds):
            seed=13000+run*10+fold;torch.manual_seed(seed);rng=np.random.default_rng(seed)
            base=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a])
            ref[b]=base.predict_proba(old[b]);ind=np.r_[b,np.arange(n,len(raw))]
            net=Fusion(raw.shape[1]).to(gpu);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.035)
            snapshots=[]
            for ep in range(20):
                net.train()
                for idx in np.array_split(rng.permutation(a),16):
                    pred=net(expert[idx],em[idx],context[idx])
                    loss=nn.functional.cross_entropy(pred,target[idx],label_smoothing=.025)
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                if ep in (7,13,19):
                    net.eval()
                    with torch.no_grad():
                        snap=np.concatenate([net(expert[j],em[j],context[j]).softmax(1).cpu().numpy() for j in np.array_split(ind,6)])
                    snapshots.append(snap)
            p=np.mean(snapshots,axis=0)
            oof[b]=p[:len(b)]
            all_tests.append(p[len(b):])
            if run==0:torch.save(net.state_dict(),out/f'fusion_fold{fold}.pt')
        mix=.5*ref+.5*oof
        rows[name]={'base':float(np.mean(ref.argmax(1)==y)),'network':float(np.mean(oof.argmax(1)==y)),'blend':float(np.mean(mix.argmax(1)==y)),
                    'base_loss':log_loss(y,ref),'blend_loss':log_loss(y,mix)}
        print(name,rows[name],flush=True)
        np.savez_compressed(out/f'fusion_{name}.npz',oof=oof,base=ref,ids=tr.id.values)
    base=LogisticRegression(C=.01,max_iter=3000).fit(old[:n],y)
    np.savez_compressed(out/'fusion_test.npz',test=np.mean(all_tests,axis=0),base=base.predict_proba(old[n:]),ids=te.id.values)
    (out/'fusion_metrics.json').write_text(json.dumps(dict(cv=rows,gpu=torch.cuda.get_device_name(0) if gpu.type=='cuda' else 'CPU',torch=str(torch.__version__)),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
