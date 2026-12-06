"""Learn to combine the whole source and short evidence passages for factual verification."""
from pathlib import Path
import gc
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from augment import augment
from compact import restore
import finetune as ft

root = Path(__file__).resolve().parent
weights = root / 'modern-weights'
train, test = [pd.read_csv(root / 'data' / f'{name}.csv') for name in ('train', 'test')]
classes = ['supported', 'contradicted', 'not_stated']
y = pd.Categorical(train.label, categories=classes).codes.astype(int)
tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def views(post, claim):
    aliases = {}
    def alias(match):
        token = match.group()
        return aliases.setdefault(token, 'объект ' + str(len(aliases) + 1))
    post = re.sub(r'⟦[^⟧]+⟧', alias, post)
    claim = re.sub(r'⟦[^⟧]+⟧', alias, claim)
    pieces = [s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+', post) if s.strip()] or [post]
    sentences = []
    for piece in pieces:
        words = piece.split()
        if len(words) <= 44:
            sentences.append(piece)
        else:
            sentences.extend(' '.join(words[i:i+40]) for i in range(0, len(words)-9, 28))
    q = ft.stem(claim)
    stems = [ft.stem(s) for s in sentences]
    relevance = [len(q & t) / max(1, len(t))**.25 for t in stems]
    order = np.argsort(-np.array(relevance), kind='stable')
    best = int(order[0])
    other = max((int(i) for i in order if i != best),
                key=lambda i: relevance[i] + .4 * len((stems[i] & q) - stems[best]), default=best)
    full = post if len(post) < 1150 else ' '.join(sentences[i] for i in sorted(order[:5]))
    return [full, sentences[best], sentences[other]], claim

def prepare(frame):
    docs, claims = [], []
    for post, claim in zip(frame.text, frame.claim):
        v, c = views(post, claim)
        docs.extend(v)
        claims.extend([c] * len(v))
    enc = tokenizer(docs, claims, truncation=True, max_length=208)
    items = [{k: v[i] for k, v in enc.items() if k != 'token_type_ids'} for i in range(len(docs))]
    return [items[i:i+3] for i in range(0, len(items), 3)]

def collate(rows):
    docs, labels = zip(*rows)
    result = tokenizer.pad([v for group in docs for v in group], return_tensors='pt', pad_to_multiple_of=8)
    return result.to(device), torch.tensor(labels, device=device)

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = AutoConfig.from_pretrained(weights, local_files_only=True)
        cfg.reference_compile = False
        cfg._attn_implementation = 'sdpa'
        self.verify = AutoModelForSequenceClassification.from_config(cfg)
        self.verify.load_state_dict(restore(weights/'modern-int4.safetensors'))
        self.calibrate = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, 3))
        nn.init.zeros_(self.calibrate[-1].weight)
        nn.init.zeros_(self.calibrate[-1].bias)

    def forward(self, inputs):
        scores = self.verify(**inputs).logits.float().reshape(-1, 3, 3)
        logp = scores.log_softmax(-1)
        passages = logp[:, 1:]
        # Entailment and contradiction may each rely on one passage. Neutrality needs both.
        pooled = torch.cat([passages[:, :, :2].amax(1), passages[:, :, 2:].amin(1)], dim=1)
        feats = torch.cat([logp[:, 0], passages.mean(1), pooled, passages[:, 0]-passages[:, 1]], 1)
        return scores[:, 0] + .24*pooled + self.calibrate(feats)

def predict(model, rows):
    out = []
    model.eval()
    with torch.inference_mode():
        for inputs, _ in DataLoader([(v,0) for v in rows],batch_size=12,collate_fn=collate):
            with torch.autocast(device, enabled=device=='cuda'):
                out.append(model(inputs).softmax(-1).cpu().numpy())
    probs=np.concatenate(out)
    if not np.isfinite(probs).all():raise ValueError('Invalid passage probabilities')
    return probs

base, target = prepare(train), prepare(test)
oof = np.zeros((len(train),3))
tests = []
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(train,y,train.text)):
    cache=root/f'passage-fold-{fold}.npz'
    if cache.exists():
        with np.load(cache) as saved:
            oof[held]=saved['valid'];tests.append(saved['test'])
        continue
    ft.seed(2642+fold)
    aug=augment(train.iloc[fit]).reset_index(drop=True)
    if len(aug)>len(fit)//3:aug=aug.sample(len(fit)//3,random_state=2642+fold)
    extra=prepare(aug)
    rows=[(base[i],int(y[i])) for i in fit]+list(zip(extra,pd.Categorical(aug.label,categories=classes).codes.astype(int)))
    model=Reader().to(device)
    loader=DataLoader(rows,batch_size=6,shuffle=True,collate_fn=collate)
    opt=torch.optim.AdamW([{'params':model.verify.parameters(),'lr':1.2e-5},
                           {'params':model.calibrate.parameters(),'lr':2e-4}],weight_decay=.012)
    steps=4*((len(loader)+1)//2)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.05*steps),max(.10,(steps-k)/(.95*steps))))
    scale=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    vs=[];ts=[]
    for epoch in range(4):
        model.train();opt.zero_grad(set_to_none=True)
        for k,(inputs,labels) in enumerate(loader):
            with torch.autocast(device,enabled=device=='cuda'):
                loss=nn.functional.cross_entropy(model(inputs),labels,label_smoothing=.02)
            scale.scale(loss/2).backward()
            if (k+1)%2==0 or k+1==len(loader):
                scale.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),1)
                old=scale.get_scale();scale.step(opt);scale.update();opt.zero_grad(set_to_none=True)
                if scale.get_scale()>=old:sch.step()
        v=predict(model,[base[i] for i in held])
        print('passage',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=2:vs.append(v);ts.append(predict(model,target))
    oof[held]=np.mean(vs,0);tests.append(np.mean(ts,0))
    np.savez(cache,valid=oof[held],test=tests[-1])
    del model,opt,sch,scale;gc.collect();torch.cuda.empty_cache()
np.savez(root/'passage-probs.npz',train=oof,test=np.mean(tests,0))
print('passage grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)
