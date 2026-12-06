"""Generate fold-independent wording variants of official training claims with offline weights."""
import gc
import re
import sqlite3
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import finetune as ft
from reader_score import initialize as load_writer

root=Path(__file__).resolve().parent
ft.seed(7242)
train=pd.read_csv(root/'data/train.csv',dtype={'id':str})
dev='cuda' if torch.cuda.is_available() else 'cpu'
def words(s):
    return re.findall(r'\w+',s.casefold().replace('ё','е'))
def compatible(a,b):
    aa=words(a);bb=words(b)
    if not aa or not bb or '⟦' in a or not .55<len(bb)/len(aa)<1.75:return False
    if len(re.findall('[а-яё]',b.lower()))<.6*sum(c.isalpha() for c in b):return False
    if re.findall(r'\d+',a)!=re.findall(r'\d+',b):return False
    neg={'не','нет','без','никто','никогда','ничего'}
    if neg.intersection(aa)!=neg.intersection(bb):return False
    similarity=SequenceMatcher(None,aa,bb,autojunk=False).ratio()
    return .32<similarity<.97 and len(set(bb))/len(bb)>.40
tokenizer=AutoTokenizer.from_pretrained(root/'reader-weights',local_files_only=True)
writer=load_writer().float().eval()
db=sqlite3.connect(root/'claim-paraphrases.sqlite')
db.execute('CREATE TABLE IF NOT EXISTS phrases (source TEXT PRIMARY KEY, rewrite TEXT NOT NULL)')
cached=dict(db.execute('SELECT source,rewrite FROM phrases'))
pending=sorted({s for s in train.claim if '⟦' not in s and s not in cached},key=lambda s:(len(s),s))
with torch.inference_mode():
    for k in range(0,len(pending),12):
        rows=pending[k:k+12]
        x=tokenizer(['paraphrase | '+s for s in rows],padding=True,truncation=True,max_length=144,return_tensors='pt').to(dev)
        z=writer.generate(**x,num_beams=2,do_sample=False,max_new_tokens=min(95,max(24,x.input_ids.shape[1]+12)),no_repeat_ngram_size=4)
        values=tokenizer.batch_decode(z,skip_special_tokens=True)
        db.executemany('INSERT OR REPLACE INTO phrases VALUES (?,?)',zip(rows,values))
        cached.update(zip(rows,values))
        if k%240==0:
            db.commit()
            print('Generated claims',k+len(rows),'of',len(pending),flush=True)
db.commit();db.close()
del writer
gc.collect();torch.cuda.empty_cache()
candidate=[(s,v) for s,v in cached.items() if compatible(s,v)]
kept={}
if candidate:
    from modern_verify import initialize as load_verifier,infer,tok
    net=load_verifier()
    def score(rows):
        a,b=zip(*rows)
        tokens=tok(list(a),list(b),max_length=200,truncation=True)
        inputs=[{key:v[i] for key,v in tokens.items() if key!='token_type_ids'} for i in range(len(a))]
        return infer(net,inputs)[:,0]
    left=score(candidate);right=score([(v,s) for s,v in candidate])
    kept={s:v for (s,v),a,b in zip(candidate,left,right) if min(a,b)>=.66}
out=train[['id']].copy()
out['variant']=[kept.get(s,'') for s in train.claim]
out.to_csv(root/'paraphrased-train.csv',index=False)
print('Train rows total, distinct surface candidates, semantically retained rows',len(train),len(candidate),int((out.variant!='').sum()),flush=True)
