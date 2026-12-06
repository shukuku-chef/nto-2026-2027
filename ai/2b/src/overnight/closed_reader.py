"""Train a multiple-choice reader on the archive's supporting passages."""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from transformers import BertConfig,BertForSequenceClassification,BertTokenizer
from sklearn.model_selection import GroupKFold

from compare import read,compare
here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
weights=base.parent/'2a'/'weights'
tok=BertTokenizer.from_pretrained(weights,local_files_only=True)
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
pred=pd.concat([read(base/('arithmetic-dense'+s+'.csv')) for s in ('-oof','')]).loc[q.index]
groups=read(data/'train_groups.csv').loc[train.index,'group']
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
def words(s):
    return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
def examples(r):
    if r.answer_format=='choice':
        return [(letter,opt[2:].strip()) for letter,opt in zip('abcd',json.loads(r.options))]
    if r.answer_format=='yesno':return [('yes','Да.'),('no','Нет.'),('promised','Пока это обещание.'),('no_info','Сведений нет.')]
    if r.answer_format=='status':return [('done','Выполнено.'),('promised','Планируется.'),('postponed','Перенесено.'),('cancelled','Отменено.')]
    return []
def encode(r,opts,ids):
    texts=[]
    for _,ans in opts:
        query=words(r.question+' '+ans)
        docs=[]
        for j in ids[:4]:
            doc=cor.loc[int(j)]
            assert str(doc.date)<=r.asked_at
            sentences=re.split(r'(?<=[.!?])\s+|\n+',doc.text)
            take=sorted(range(len(sentences)),key=lambda k:-len(query & words(sentences[k])))[:2]
            text=' '.join(sentences[k] for k in sorted(take))
            docs.append(str(doc.date)+' '+text[:250])
        texts.append(' '.join(docs))
    encoded=tok([r.question+' Ответ: '+a+' На '+r.asked_at for _,a in opts],texts,
                truncation='only_second',max_length=320)
    return [{key:vals[k] for key,vals in encoded.items()} for k in range(len(opts))]
options,views={},{}
for i,r in enumerate(q.itertuples()):
    opts=examples(r)
    if not opts:continue
    options[i]=[a for a,_ in opts]
    given=pred.evidence.iat[i].split()
    contexts=[given]
    if i<len(train):
        oracle=[j for j in r.evidence.split() if str(cor.at[int(j),'date'])<=r.asked_at]
        if oracle:
            shuffled=list(dict.fromkeys(oracle[:3]+given))[:4]
            np.random.default_rng(42+i).shuffle(shuffled)
            contexts.append(shuffled)
    views[i]=[encode(r,opts,ctx) for ctx in contexts]

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=BertConfig.from_pretrained(weights,local_files_only=True)
        state=load_file(str(weights/'rubert-int8.safetensors'))
        with torch.device('meta'):
            original=BertForSequenceClassification(cfg)
        params={}
        for name,value in state.items():
            if name.endswith('.scale') or name.endswith('position_ids'): continue
            tensor=value.to(device='cuda',dtype=torch.float32)
            if name+'.scale' in state:
                tensor*=state[name+'.scale'].to(device='cuda',dtype=torch.float32)
            params[name]=tensor
        original.load_state_dict(params,strict=True,assign=True)
        self.bert=original.bert
        self.bert.embeddings.position_ids=torch.arange(cfg.max_position_embeddings,device='cuda').expand((1,-1))
        self.bert.embeddings.token_type_ids=torch.zeros_like(self.bert.embeddings.position_ids)
        self.bert.requires_grad_(False)
        for layer in self.bert.encoder.layer[-3:]: layer.requires_grad_(True)
        self.head=nn.Linear(cfg.hidden_size,1,device='cuda')
    def forward(self,batch):
        state=self.bert(**batch).last_hidden_state[:,0]
        return self.head(state).flatten()

def batch(model,indices,variant):
    entries=[views[i][v] for i,v in zip(indices,variant)]
    inp=tok.pad([x for row in entries for x in row],return_tensors='pt').to('cuda')
    with torch.autocast('cuda',dtype=torch.float16):
        scores=model(inp).float()
    return torch.split(scores,[len(row) for row in entries])

folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
def fit_fold(fit,held,k):
    path=here/f'closed-fold-{k}.json'
    if path.exists():return json.loads(path.read_text())
    torch.manual_seed(42+k)
    rng=np.random.default_rng(42+k)
    model=Reader()
    optimizer=torch.optim.AdamW([{'params':[p for p in model.bert.parameters() if p.requires_grad],'lr':1.5e-5},
                                  {'params':model.head.parameters(),'lr':1.2e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    fit=[i for i in fit if i in options and train.answer.iat[i] in options[i]]
    held=[i for i in held if i in options]
    results={q.index[i]:[] for i in held}
    for epoch in range(3):
        model.train()
        order=rng.permutation(fit)
        for start in range(0,len(order),5):
            ix=order[start:start+5]
            variant=[int(len(views[i])>1 and rng.random()<.45) for i in ix]
            scores=batch(model,ix,variant)
            loss=torch.stack([-F.log_softmax(s,dim=0)[options[i].index(train.answer.iat[i])] for i,s in zip(ix,scores)]).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
        if epoch>=1:
            model.eval()
            with torch.inference_mode():
                for j in range(0,len(held),6):
                    ix=held[j:j+6]
                    logits=batch(model,ix,[0]*len(ix))
                    for i,s in zip(ix,logits):
                        results[q.index[i]].append(s.cpu().tolist())
            if k==4:
                params={n:p.detach().half().cpu().contiguous() for n,p in model.named_parameters() if p.requires_grad}
                save_file(params,str(here/f'closed-epoch-{epoch+1}.safetensors'))
    output={qid:np.mean(vals,axis=0).tolist() for qid,vals in results.items()}
    path.write_text(json.dumps(output))
    return output
for k,(fit,held) in enumerate(folds):
    logits=fit_fold(fit,held,k)
    for i in held:
        if i in options:pred.iat[i,pred.columns.get_loc('answer')]=options[i][np.argmax(logits[q.index[i]])]
    print('fold',k,flush=True)
for subset,s in [(train,'-oof'),(test,'')]:
    pred.loc[subset.index].to_csv(here/('closed'+s+'.csv'))
compare(base/'arithmetic-dense-oof.csv',here/'closed-oof.csv')
