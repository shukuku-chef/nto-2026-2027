"""Token-to-token MaxSim on the 45 shortlisted passages; no label access."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
root=Path(__file__).resolve().parent
tokens=np.load(root/'e5-tokens.npy',mmap_mode='r')
candidates=np.load(root/'retrieval-candidates.npz')['idx']
nq=len(candidates)
indices=np.unique(np.r_[np.arange(nq),candidates.ravel()+nq])
reverse=np.zeros(len(tokens),dtype=int);reverse[indices]=np.arange(len(indices))
length=(tokens!=1).sum(1)
cache=np.lib.format.open_memmap(root/'late-hidden.npy',mode='w+',dtype=np.float16,shape=(len(indices),128,384))
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
model=ort.InferenceSession(str(root/'weights/model_qint8_avx512_vnni.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
order=indices[np.argsort(length[indices],kind='stable')]
for k in range(0,len(order),32):
    ix=order[k:k+32];size=max(length[ix]);ids=tokens[ix,:size].astype('int64')
    mask=(ids!=1).astype('int64')
    params={'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
    h=model.run(None,{p.name:params[p.name] for p in model.get_inputs()})[0]
    h/=np.linalg.norm(h,axis=2,keepdims=True).clip(1e-9)
    cache[reverse[ix],:size]=h
    if k%2048==0:print('encoded',k,len(indices),flush=True)
cache.flush()
df=np.zeros(tokens.max()+1,dtype=int)
for row in tokens[nq:]:df[np.unique(row)]+=1
idf=np.log1p((len(tokens)-nq)/(df+1))
output=[]
for i,ix in enumerate(candidates):
    qt=tokens[i,3:length[i]-1]
    q=cache[reverse[i],3:length[i]-1].astype('float32')
    rows=[]
    for j in ix+nq:
        doc=cache[reverse[j],3:length[j]-1].astype('float32')
        if not len(q) or not len(doc):
            rows.append(np.zeros(9));continue
        sim=q@doc.T
        mx=sim.max(1)
        rare=np.argsort(idf[qt])[-min(5,len(qt)):]
        rows.append([mx.mean(),np.average(mx,weights=idf[qt]),mx[rare].mean(),mx.min(),np.quantile(mx,.2),mx.max(),sim.max(0).mean(),np.mean(mx>.9),np.mean(mx>.85)])
    output.append(rows)
np.save(root/'late-features.npy',np.asarray(output,dtype='float32'))
