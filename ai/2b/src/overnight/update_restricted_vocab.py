"""Migrate the in-progress conversion to the vocabulary selected without answer labels."""
from pathlib import Path
import json
from safetensors.numpy import save_file
from safetensors import safe_open
from compact_embedding import pack,unpack
b=Path(__file__).resolve().parent/'nf4-compact'
old=json.loads((b/'vocabulary.json').read_text())
new=json.loads((b/'vocabulary-fixed.json').read_text())
lookup={k:i for i,k in enumerate(old['ids'])}
assert set(new['ids'])<=set(old['ids'])
path=b/'model/part-1-0000.safetensors'
with safe_open(path,framework='numpy') as f:table=f.get_tensor('model.embed_tokens.weight')
assert len(table)==len(old['ids'])
table=table[[lookup[k] for k in new['ids']]]
tmp=path.with_suffix('.fixed')
save_file({'model.embed_tokens.weight':table},str(tmp),metadata={'format':'pt'})
tmp.replace(path)
config=b/'model/config.json'
spec=json.loads(config.read_text())
spec['vocab_size']=len(new['ids'])
for k in ('pad_token_id','bos_token_id','eos_token_id'):
    if spec.get(k) is not None:spec[k]=new['ids'].index(old['ids'][spec[k]])
config.write_text(json.dumps(spec,indent=2))
(b/'vocabulary-fixed.json').replace(b/'vocabulary.json')
pack(path,b/'vocabulary.json',b/'embedding.npz')
unpack(b/'embedding.npz',b/'embedding-runtime.safetensors')
print('fixed vocabulary',len(old['ids']),len(new['ids']),len(old['keep_fp16']),len(new['keep_fp16']))
