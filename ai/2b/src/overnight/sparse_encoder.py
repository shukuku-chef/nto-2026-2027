"""Store the archive encoder with a smaller word-embedding table."""
import argparse
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

WORD='embeddings.word_embeddings.weight'

def choose(folder,data,output):
    import pandas as pd
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    counts=np.zeros(tok.get_vocab_size(),np.int64)
    def add(txt):
        batch=tok.encode_batch(txt,add_special_tokens=True)
        for t in batch:np.add.at(counts,t.ids,1)
    for batch in pq.ParquetFile(data/'corpus.parquet').iter_batches(columns=['text'],batch_size=200):
        add([v or '' for v in batch.column(0).to_pylist()])
    train=pd.read_csv(data/'train.csv',dtype=str,keep_default_na=False)
    add((train.question+' '+train.options+' '+train.unit).to_list())
    add(['query: passage: '+v for v in ['','ответ','текст','пост','дата','число']])
    np.save(output,counts)
    print('seen IDs',int((counts>0).sum()),'tokens',int(counts.sum()),flush=True)

def encode(weights,counts,path,limit):
    with safe_open(weights,framework='numpy') as f:
        state={k:f.get_tensor(k) for k in f.keys() if k!=WORD}
        table=f.get_tensor(WORD)
        ranked=np.argsort(-counts,kind='stable')
        keep=np.unique(np.r_[np.arange(5),ranked[:limit]])
        state['archive_rows']=keep.astype('int32')
        state['archive_word_embeddings']=np.ascontiguousarray(table[keep])
        state['archive_shape']=np.array(table.shape,dtype=np.int32)
    save_file(state,str(path),metadata={'format':'np'})
    print('embedding rows',len(keep),'coverage',counts[keep].sum()/counts.sum(),flush=True)

def decode(path,output):
    with safe_open(path,framework='numpy') as f:
        state={k:f.get_tensor(k) for k in f.keys() if not k.startswith('archive_')}
        keep=f.get_tensor('archive_rows')
        rows=f.get_tensor('archive_word_embeddings')
        shape=f.get_tensor('archive_shape')
        table=np.broadcast_to(rows[int(np.flatnonzero(keep==3)[0])],tuple(shape)).copy()
        table[keep]=rows
        state[WORD]=table
    save_file(state,str(output),metadata={'format':'pt'})

def onnx_unknown(sparse,path):
    import onnx
    from onnx import numpy_helper
    with safe_open(sparse,framework='numpy') as f:known=f.get_tensor('archive_rows')
    graph=onnx.load(str(path))
    tensors=[t for t in graph.graph.initializer if t.name.endswith('word_embeddings.weight_quantized')]
    assert len(tensors)==1
    t=tensors[0]
    values=numpy_helper.to_array(t).copy()
    mask=np.ones(len(values),dtype=bool)
    mask[known]=False
    values[mask]=values[3]
    t.raw_data=values.tobytes()
    tmp=path.with_suffix('.tmp')
    onnx.save(graph,str(tmp))
    tmp.replace(path)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['count','pack','unpack','onnx-unk'])
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--keep',type=int,default=30000)
    args=p.parse_args()
    if args.action=='count':choose(*args.paths)
    elif args.action=='pack':
        w,c,path=args.paths
        encode(w,np.load(c),path,args.keep)
    elif args.action=='onnx-unk':onnx_unknown(*args.paths)
    else:decode(*args.paths)
