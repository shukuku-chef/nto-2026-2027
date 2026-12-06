"""Index the full corpus with offline multilingual-E5-small weights on a T4."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModel

root=Path(__file__).resolve().parent
weights=root/'e5-fp16' if (root/'e5-fp16').is_dir() else root/'e5-source'
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
model=AutoModel.from_pretrained(weights,local_files_only=True,torch_dtype=torch.float16 if dev=='cuda' else torch.float32).eval().to(dev)
qs=pd.concat([pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test')])
docs=['query: '+s for s in qs.question]+['passage: '+s for s in pd.read_parquet(root/'data/corpus.parquet',columns=['text']).text.fillna('')]
out=np.lib.format.open_memmap(root/'e5-vectors.npy',mode='w+',dtype='float32',shape=(len(docs),384))
order=np.argsort([len(s) for s in docs],kind='stable')
with torch.inference_mode():
    for start in range(0,len(docs),64):
        indices=order[start:start+64]
        inp=tok([docs[i] for i in indices],return_tensors='pt',padding=True,truncation=True,max_length=192).to(dev)
        states=model(**inp).last_hidden_state.float()
        mask=inp.attention_mask[:,:,None]
        result=(states*mask).sum(1)/mask.sum(1)
        out[indices]=torch.nn.functional.normalize(result,dim=1).cpu().numpy()
        if start%8192==0:print(start,len(docs),flush=True)
out.flush()
