"""Tokenize the official corpus, then encode with the pinned multilingual E5."""
import argparse
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('action',choices=['tokenize','encode'])
parser.add_argument('--threads',default=4,type=int)
args=parser.parse_args()
if args.action=='tokenize':
    import pandas as pd
    import sentencepiece as sp
    spm=sp.SentencePieceProcessor(model_file=str(root/'weights/sentencepiece.bpe.model'))
    qs=pd.concat([pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test')])
    docs=['query: '+s for s in qs.question]
    docs+=['passage: '+s for s in pd.read_parquet(root/'data/corpus.parquet',columns=['text']).text.fillna('')]
    tokens=np.ones((len(docs),128),dtype=np.int32)
    for i in range(0,len(docs),512):
        encoded=spm.encode([s[:1700] for s in docs[i:i+512]],num_threads=args.threads)
        for j,seq in enumerate(encoded,i):
            vals=[0]+[x+1 if x else 3 for x in seq[:126]]+[2]
            tokens[j,:len(vals)]=vals
    np.save(root/'e5-tokens.npy',tokens)
else:
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=args.threads
    opts.inter_op_num_threads=1
    model=ort.InferenceSession(str(root/'weights/model_qint8_avx512_vnni.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    tokens=np.load(root/'e5-tokens.npy',mmap_mode='r')
    lengths=(tokens!=1).sum(1)
    ix=np.argsort(lengths,kind='stable')
    # Compute queries and candidate passages first to allow an early retrieval evaluation.
    candidate_file=root/'candidate-indices.npy'
    if candidate_file.exists():
        priority=np.r_[np.arange(1200),1200+np.unique(np.load(candidate_file))]
        selected=np.isin(ix,priority)
        ix=np.r_[ix[selected],ix[~selected]]
    path=root/'e5-vectors.npy'
    if not path.exists():
        vec=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(tokens),384));vec[:]=0;vec.flush();del vec
    vec=np.load(path,mmap_mode='r+')
    ix=ix[np.abs(vec[ix,0])<1e-15]
    for start in range(0,len(ix),32):
        inds=ix[start:start+32]
        ids=tokens[inds,:lengths[inds].max()].astype('int64')
        mask=(ids!=1).astype('int64')
        params={'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
        h=model.run(None,{i.name:params[i.name] for i in model.get_inputs()})[0]
        v=(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        vec[inds]=v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-12)
        if start%2048==0:
            vec.flush();print(start,len(ix),flush=True)
    vec.flush()
