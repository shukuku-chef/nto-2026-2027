"""Find passage windows that match each endpoint of a duration question."""
from pathlib import Path
import argparse
import json

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from interval_pool import questions, posts, by_id, events, root

parser = argparse.ArgumentParser()
parser.add_argument('--expand', action='store_true')
args = parser.parse_args()

data = root.parent
raw = np.load(data/'retrieval-candidates.npz')['idx']
has_cache=(data/'late-hidden.npy').exists() and (data/'e5-tokens.npy').exists()
if has_cache:
    tokens=np.load(data/'e5-tokens.npy',mmap_mode='r')
    hidden=np.load(data/'late-hidden.npy',mmap_mode='r')
    keys=np.unique(np.r_[np.arange(len(raw)),raw.ravel()+len(raw)])
    assert len(keys)==len(hidden)
    pos={int(i):j for j,i in enumerate(keys)}
    length=(tokens!=1).sum(axis=1)
else:
    pos={}
loc = [json.loads(s) for s in (root/'checks/event-locations.jsonl').read_text().splitlines()]
if args.expand:
    linked = json.loads((root/'linked-posts.json').read_text())
    search = json.loads((root/'checks/endpoint-search.json').read_text())
    for row in loc:
        qid = row['qid']
        ids = row['scores'][0]
        for side in range(2):
            ids.update({str(p):0 for p in linked[qid][side][:18] if str(p) not in ids})
            ids.update({p:0 for p in list(search[qid][side])[:12] if p not in ids})
tok = AutoTokenizer.from_pretrained(data/'e5-fp16',local_files_only=True)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1
model = ort.InferenceSession(str(data/'weights/model_qint8_avx512_vnni.onnx'),sess_options=opts,
                             providers=['CPUExecutionProvider'])
names={p.name for p in model.get_inputs()}

def encode(ids, mask):
    args={'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
    h=model.run(None,{k:args[k] for k in names})[0]
    h/=np.linalg.norm(h,axis=-1,keepdims=True).clip(1e-8)
    return h

queries = [s for item in loc for s in events(questions.at[item['qid'],'question'])]
query_sentences=[]
for start in range(0,len(queries),24):
    chunk=queries[start:start+24]
    batch=tok(['query: '+s for s in chunk],padding=True,truncation=True,max_length=96,return_tensors='np')
    mask=batch.attention_mask
    q=encode(batch.input_ids,mask)
    query_sentences.extend(q[j,3:int(mask[j].sum())-1] for j in range(len(chunk)))
all_ids=sorted({int(pid) for item in loc for pid in item['scores'][0]})
doc_ix=dict(zip(all_ids,map(int,by_id.get_indexer(all_ids)+len(raw))))
assert min(doc_ix.values())>=len(raw)
missing=[ix for ix in doc_ix.values() if ix not in pos]
if has_cache:
    missing.sort(key=lambda i:length[i])
other={}
for start in range(0,len(missing),32):
    ids=missing[start:start+32]
    if has_cache:
        step=tokens[ids,:int(max(length[ids]))].astype('int64')
        mask=(step!=1).astype('int64')
    else:
        texts=posts.text.iloc[np.array(ids)-len(raw)].tolist()
        encoded=tok(['passage: '+s for s in texts],padding=True,truncation=True,max_length=128,return_tensors='np')
        step,mask=encoded.input_ids,encoded.attention_mask
    h=encode(step,mask)
    for j,key in enumerate(ids):
        other[key]=h[j,3:int(mask[j].sum())-1].astype('float16')
print('Documents',len(all_ids),'fresh encodings',len(other),flush=True)

def passage(key):
    if key in pos:
        return hidden[pos[key],3:length[key]-1].astype('float32')
    return other[key].astype('float32')

def summary(q, d):
    if not len(q) or not len(d):
        return [0.,0.,0.]
    sim=q@d.T
    pooled=sim.max(1)
    chunks=[sim[:,i:i+32].max(1).mean() for i in range(0,sim.shape[1],20)]
    return [float(pooled.mean()),float(max(chunks)),float(np.quantile(pooled,.2))]

target=root/'checks'/('endpoint-tokens-expanded.jsonl' if args.expand else 'endpoint-tokens.jsonl')
with target.open('w') as f:
    for k,item in enumerate(loc):
        sides=[{} for _ in range(2)]
        for p in item['scores'][0]:
            d=passage(doc_ix[int(p)])
            for j in range(2):
                sides[j][p]=summary(query_sentences[2*k+j],d)
        f.write(json.dumps({'qid':item['qid'],'features':sides})+'\n')
print('Endpoint token lists:',len(loc),flush=True)
