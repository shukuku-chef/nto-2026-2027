"""Translate the official posts and claims with the packaged Russian T5, recording aggregate quality checks."""
from pathlib import Path
import json,os,re,sqlite3
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from reader_score import initialize
import finetune as ft

root=Path(__file__).resolve().parent
ft.seed(42);torch.set_num_threads(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
if dev=='cuda' and 'NTO_TRANSLATE_FRACTION' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['NTO_TRANSLATE_FRACTION']))
use_marian=os.getenv('NTO_TRANSLATOR')=='marian'
if use_marian:
    from transformers import MarianMTModel,MarianConfig
    from compact import restore
    weights=root/'mt-weights'
    net=MarianMTModel(MarianConfig.from_pretrained(weights,local_files_only=True))
    state=restore(weights/'marian-int4.safetensors')
    for alias,original in json.loads((weights/'aliases.json').read_text()).items():state[alias]=state[original]
    expected=net.state_dict()
    if 'lm_head.weight' in expected and 'lm_head.weight' not in state:state['lm_head.weight']=state['model.shared.weight']
    missing,extra=net.load_state_dict(state,strict=False)
    if any(k for k in missing if not k.endswith('embed_positions.weight')) or any(k for k in extra if not k.endswith(('version','_float_tensor'))):raise ValueError((missing,extra))
    del state,expected
    net=net.eval().to(dev);tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
else:
    net=initialize();tok=AutoTokenizer.from_pretrained(root/'reader-weights',local_files_only=True)
prefix='mt-' if use_marian else 't5-verified-'
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
frame=pd.concat([tr,te],ignore_index=True)
posts={};claims={}
for doc,g in frame.groupby('text',sort=False):
    entities={}
    def alias(m):
        v=m.group()
        if v not in entities:entities[v]='объект '+str(len(entities)+1)
        return entities[v]
    post=re.sub('⟦[^⟧]+⟧',alias,doc)
    chunks=[];current=''
    for sent in re.split(r'(?<=[.!?;])\s+|\n+',post):
        if not sent.strip():continue
        for part in [' '.join(sent.split()[i:i+55]) for i in range(0,len(sent.split()),55)]:
            if current and len(current)+len(part)>260:chunks.append(current);current=''
            current=(current+' '+part).strip()
    if current:chunks.append(current)
    posts[doc]=chunks or [post]
    for i,c in g.claim.items():claims[i]=re.sub('⟦[^⟧]+⟧',alias,c)
alltext=list(dict.fromkeys([s for chunks in posts.values() for s in chunks]+list(claims.values())))
cache=sqlite3.connect(root/(prefix+'translation-cache.sqlite'))
cache.execute('CREATE TABLE IF NOT EXISTS translation (source TEXT PRIMARY KEY, output TEXT NOT NULL)')
translated=dict(cache.execute('SELECT source,output FROM translation'))
todo=sorted([s for s in alltext if s not in translated],key=len)
print('Translation segments',len(alltext),'remaining',len(todo),flush=True)
batch=int(os.getenv('NTO_TRANSLATE_BATCH','12'))
with torch.inference_mode():
    for lo in range(0,len(todo),batch):
        texts=todo[lo:lo+batch]
        x=tok([s if use_marian else 'translate ru-en | '+s for s in texts],return_tensors='pt',padding=True,truncation=True,max_length=192).to(dev)
        limit=min(190,int(x.input_ids.size(1)*1.45)+18)
        def generate(amp):
            with torch.autocast(dev,enabled=amp):
                ids=net.generate(**x,num_beams=2,do_sample=False,max_new_tokens=limit,early_stopping=True,repetition_penalty=1.05)
            return tok.batch_decode(ids,skip_special_tokens=True)
        result=generate(dev=='cuda' and use_marian)
        if use_marian and any(len(re.findall('[А-Яа-яЁё]',src))>8 and not re.search('[A-Za-z]',out) for src,out in zip(texts,result)):
            result=generate(False)
        for s,out in zip(texts,result):
            out=out.strip()
            if not out and len(re.findall('[А-Яа-яЁё]',s))>8:raise ValueError('Empty translation of a Russian passage')
            out=out or s;translated[s]=out
            cache.execute('INSERT OR REPLACE INTO translation VALUES (?,?)',(s,out))
        if lo%(batch*12)==0:cache.commit()
        if lo%(batch*50)==0:print('translation complete',lo,len(todo),flush=True)
cache.commit();cache.close()
output=frame[['id']].copy()
output['text']=[' '.join(translated[s] for s in posts[p]) for p in frame.text]
output['claim']=[translated[claims[i]] for i in frame.index]
latin=output.claim.str.count('[A-Za-z]').sum()
cyrillic=output.claim.str.count('[А-Яа-яЁё]').sum()
fraction=latin/max(1,latin+cyrillic)
print('English letters among claim letters',fraction,flush=True)
if fraction<.75:raise ValueError('Insufficient English text in translated claims')
path=root/(prefix+'translated.csv');tmp=path.with_suffix('.tmp');output.to_csv(tmp,index=False);tmp.replace(path)
numbers=lambda s:set(re.findall(r'\b\d+\b',s))
relevant=[s for s in alltext if numbers(s)]
preserved=np.mean([numbers(s)<=numbers(translated[s]) for s in relevant]) if relevant else 1
print('translation rows',len(output),'all numbers retained in fraction of numeric segments',preserved,'empty',int(output.claim.str.strip().eq('').sum()),flush=True)
