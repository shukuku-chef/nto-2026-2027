"""Verify the archive vocabulary and stage its exact BF16 embeddings."""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from compact_embedding import lossless,unpack
from tokenizers import Tokenizer

root=Path(__file__).resolve().parent
b=root/'nf4-compact'
job=root/'kaggle/word-rows-output'
new=json.loads((job/'vocabulary.json').read_text())
assert new==json.loads((b/'vocabulary-expanded.json').read_text())
old=json.loads((b/'vocabulary.json').read_text())
tokenizer=Tokenizer.from_file(str(b/'tokenizer/tokenizer.json'))
keep=set(new['ids'])
for text in ['<|im_start|>system\n','<|im_start|>user\n','<|im_start|>assistant\n<think>\n\n</think>\n\n',
             'yes','no','promised','done','postponed','cancelled','skip','no_info','a','b','c','d']:
    assert set(tokenizer.encode(text,add_special_tokens=False).ids)<=keep
assert set(old['ids'])<=keep
p=job/'text-rows.safetensors'
with safe_open(str(p),framework='numpy') as f,safe_open(str(b/'model/part-1-0000.safetensors'),framework='numpy') as source:
    neww=f.get_tensor('model.embed_tokens.weight')
    oldw=source.get_tensor('model.embed_tokens.weight')
    idx=np.searchsorted(new['ids'],old['ids'])
    for s in range(0,len(idx),256):
        assert np.array_equal(neww[idx[s:s+256]],oldw[s:s+256])
packed=job/'embedding.npz'
lossless(p,packed)
test=job/'decoded.tmp'
unpack(packed,test)
import hashlib
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
assert sha(p)==sha(test)
test.unlink()
cfg=json.loads((b/'model/config.json').read_text())
cfg['vocab_size']=len(new['ids'])
for n in ('bos_token_id','pad_token_id','eos_token_id'):
    if cfg.get(n) is not None:cfg[n]=new['ids'].index(old['ids'][cfg[n]])
(job/'config.json').write_text(json.dumps(cfg,indent=2))
print('exact archive rows',len(keep),'coverage',new['corpus_coverage'],'compressed bytes',packed.stat().st_size,flush=True)
