"""Pack the retained input embeddings in four bits and preserve the answer symbols exactly."""
from pathlib import Path
import argparse
import json
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

key='model.embed_tokens.weight'

def pack(source,vocabulary,target):
    vocab=json.loads(vocabulary.read_text())
    indexes={v:i for i,v in enumerate(vocab['ids'])}
    keep=np.array([indexes[v] for v in vocab['keep_fp16']],dtype='int32')
    with safe_open(source,framework='numpy') as weights:table=weights.get_tensor(key)
    quant=np.empty((len(table),table.shape[1]//2),dtype='uint8')
    scales=np.empty((len(table),table.shape[1]//64),dtype='float16')
    for start in range(0,len(table),256):
        x=table[start:start+256].astype('float32').reshape(-1,table.shape[1]//64,64)
        scale=np.maximum(abs(x).max(2)/7,1e-8).astype('float16')
        y=(np.rint(x/scale.astype('float32')[:,:,None]).clip(-7,7)+7).astype('uint8').reshape(-1,table.shape[1])
        quant[start:start+len(x)]=y[:,::2]|(y[:,1::2]<<4)
        scales[start:start+len(x)]=scale
    np.savez_compressed(target,quant=quant,scales=scales,exact_ids=keep,exact=table[keep])

def lossless(source,target):
    # The official embedding table was stored in BF16. Splitting its two bytes
    # lets ZIP compress the repeated exponent patterns separately.
    with safe_open(source,framework='numpy') as weights:table=weights.get_tensor(key)
    high=np.empty(table.shape,dtype='uint8')
    low=np.empty(table.shape,dtype='uint8')
    for s in range(0,len(table),256):
        block=table[s:s+256]
        words=block.astype('float32').view('uint32')>>16
        assert np.array_equal((words<<16).view('float32').astype('float16'),block)
        high[s:s+len(block)]=words>>8
        low[s:s+len(block)]=words&255
    np.savez_compressed(target,high=high,low=low)

def unpack(source,target):
    with np.load(source) as a:
        if 'high' in a:
            high,low=a['high'],a['low']
            rows=np.empty(high.shape,dtype='float16')
            for s in range(0,len(rows),256):
                bits=high[s:s+256].astype('uint32')<<24 | low[s:s+256].astype('uint32')<<16
                rows[s:s+len(bits)]=bits.view('float32').astype('float16')
            save_file({key:rows},str(target),metadata={'format':'pt'})
            return
        q=a['quant'];sc=a['scales']
        rows=np.empty((len(q),q.shape[1]*2),dtype='float16')
        for s in range(0,len(q),256):
            v=q[s:s+256]
            y=np.empty((len(v),rows.shape[1]),dtype='float32')
            y[:,::2]=v&15
            y[:,1::2]=v>>4
            rows[s:s+len(v)]=((y-7).reshape(len(v),-1,64)*sc[s:s+len(v),:,None]).reshape(len(v),-1)
        rows[a['exact_ids']]=a['exact']
    save_file({key:rows},str(target),metadata={'format':'pt'})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['pack','unpack','lossless'])
    p.add_argument('files',nargs='+',type=Path)
    args=p.parse_args()
    {'pack':pack,'unpack':unpack,'lossless':lossless}[args.action](*args.files)
