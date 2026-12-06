"""Extract frozen Russian NLI scores, fully offline."""
import argparse
import csv
import re
from pathlib import Path
import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
from safetensors.torch import load_file, save_file

root=Path(__file__).resolve().parent
weights=root/'weights'
parser=argparse.ArgumentParser()
parser.add_argument('--threads',type=int,default=5)
parser.add_argument('--batch',type=int,default=12)
args=parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(42)
packed=weights/'rubert-int8.safetensors'
if not packed.exists():
    src=load_file(str(weights/'model.safetensors'))
    state={}
    for name,w in src.items():
        if w.ndim==2 and w.is_floating_point():
            scale=w.abs().amax(dim=1,keepdim=True).clamp_min(1e-12)/127
            state[name]=(w/scale).round().clamp(-127,127).to(torch.int8)
            state[name+'.scale']=scale
        else:
            state[name]=w
    save_file(state,str(packed))
    del state,src
state=load_file(str(packed))
if '_retained_token_ids' in state:
    from prune import expand_rows
    state=expand_rows(state)
params={k:(v.float()*state[k+'.scale'] if k+'.scale' in state else v) for k,v in state.items() if not k.endswith('.scale')}
model=BertForSequenceClassification(BertConfig.from_pretrained(weights,local_files_only=True))
missing,extra=model.load_state_dict(params,strict=False)
assert not missing and all(k.endswith('position_ids') for k in extra),(missing,extra)
del params,state
model.eval()
if torch.cuda.is_available():
    model=model.cuda().half()
else:
    model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
tok=BertTokenizer.from_pretrained(str(weights),local_files_only=True)
def focus(p,c):
    sentences=re.split(r'(?<=[.!?])\s+|\n+',p)
    words=lambda s:set(w[:5] for w in re.findall(r'\w+',s.lower()) if len(w)>2)
    q=words(c)
    order=sorted(range(len(sentences)),key=lambda i:len(words(sentences[i])&q),reverse=True)
    return ' '.join(sentences[i] for i in sorted(order[:3]))
rows=[]
for part in ('train','test'):
    with open(root/'data'/f'{part}.csv') as f: rows+=list(csv.DictReader(f))
def normalize(s):
    return re.sub(r'⟦[^⟧]+⟧','[MASK]',s)
docs=[(normalize(focus(r['text'],r['claim'])),normalize(r['claim'])) for r in rows]
tokens=tok([p for p,c in docs],[c for p,c in docs],max_length=192,truncation=True,padding=False)
order=np.argsort([len(t) for t in tokens['input_ids']])
out=np.zeros((len(order),3))
with torch.inference_mode():
    for start in range(0,len(order),args.batch):
        inds=order[start:start+args.batch]
        inp=tok.pad([{k:tokens[k][i] for k in tokens} for i in inds],return_tensors='pt')
        inp={k:v.to(next(model.parameters()).device) for k,v in inp.items()}
        out[inds]=model(**inp).logits.float().cpu().numpy()
        if start%(args.batch*50)==0:print(start,len(rows),flush=True)
np.save(root/'nli.npy',out)
