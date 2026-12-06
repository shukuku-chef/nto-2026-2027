"""Store the original embedding rows used by the training vocabulary plus common tokens."""
import argparse
from pathlib import Path
import shutil
import zipfile
import numpy as np
import torch
from safetensors.torch import load_file,save_file
from transformers import AutoTokenizer

def expand_rows(state):
    indices=state.pop('_retained_token_ids',None)
    if indices is None:return state
    size,unknown=state.pop('_vocab_size_and_unk').tolist()
    cold=state.pop('_cold_embeddings',None)
    means=state.pop('_cold_means',None)
    omitted=torch.ones(size,dtype=torch.bool)
    omitted[indices.long()]=False
    positions=torch.nonzero(omitted).flatten()
    for key in list(state):
        if '.word_embeddings.weight' not in key:continue
        rows=state[key]
        fallback=rows[torch.searchsorted(indices,torch.tensor(unknown,dtype=indices.dtype)).item()]
        full=fallback.unsqueeze(0).expand(size,*fallback.shape).clone()
        full.index_copy_(0,indices.long(),rows)
        if cold is not None:
            if key.endswith('.scale4') or key.endswith('.scale'):
                full[positions]=means[:,None].to(full.dtype)
            else:
                four=rows.dtype==torch.uint8
                for lo in range(0,len(positions),1024):
                    raw=cold[lo:lo+1024]
                    if four:
                        bits=torch.stack([(raw>>k)&1 for k in range(8)],dim=-1).flatten(1)
                        codes=7+2*bits
                        packed=(codes[:,::2]<<4)|codes[:,1::2]
                    else:
                        bits=torch.stack([(raw>>(2*k))&3 for k in range(4)],dim=-1).flatten(1)
                        packed=torch.tensor([-36,-10,10,36],dtype=torch.int8)[bits.long()]
                    full[positions[lo:lo+len(raw)]]=packed
        state[key]=full
    return state

def encode_cold(state,key,indices):
    retained=torch.zeros(len(state[key]),dtype=torch.bool)
    retained[indices]=True
    positions=torch.nonzero(~retained).flatten()
    four=key+'.scale4' in state
    blocks=[];scales=[]
    for lo in range(0,len(positions),1024):
        ix=positions[lo:lo+1024]
        raw=state[key][ix]
        if four:
            q=torch.stack((raw>>4,raw&15),dim=-1).reshape(len(raw),-1,64).float()-8
            values=(q*state[key+'.scale4'][ix,:,None]).flatten(1)
        else:
            values=raw.float()*state[key+'.scale'][ix]
        mean=values.abs().mean(1).clamp_min(1e-10)
        if four:
            raw=(values>0).to(torch.uint8).reshape(len(ix),-1,8)
            packed=sum(raw[:,:,k]<<k for k in range(8))
        else:
            bits=(values>0).to(torch.uint8)+(values>1.15*mean[:,None]).to(torch.uint8)+(values>=-1.15*mean[:,None]).to(torch.uint8)
            raw=bits.reshape(len(ix),-1,4)
            packed=sum(raw[:,:,k]<<(2*k) for k in range(4))
            mean=mean/20
        blocks.append(packed);scales.append(mean.half())
    state['_cold_embeddings']=torch.cat(blocks)
    state['_cold_means']=torch.cat(scales)

def main():
    import finetune
    import pandas as pd
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--encoder',required=True,choices=['bert','deberta'])
    args=parser.parse_args()
    finetune.backbone='rubert' if args.encoder=='bert' else 'deberta'
    src=root/('weights' if args.encoder=='bert' else 'deberta-weights')
    target=root/'compact-combined'/src.name
    target.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    packed=next(src.glob('*.safetensors'))
    state=load_file(str(packed))
    key=next(k for k in state if k.endswith('word_embeddings.weight'))
    size=state[key].shape[0]
    tr=pd.read_csv(root/'data/train.csv',dtype=str)
    # Only train determines the representation. Reserve early common wordpieces as well.
    keep=set(range(min(8000,size)))|set(tok.all_special_ids)
    def tokens(frame):
        first,second=finetune.prepare(frame)
        ids=set()
        for texts in (first,second):
            for start in range(0,len(texts),128):
                ids.update(i for row in tok(texts[start:start+128],add_special_tokens=True,verbose=False)['input_ids'] for i in row)
        return ids
    keep.update(tokens(tr))
    # Pair and counterfactual models reuse training text but may produce extra token boundaries.
    from augment import augment
    synthetic=augment(tr)
    keep.update(tokens(synthetic.reset_index(drop=True)))
    keep.update(tok.encode('А: Б: [SEP]'))
    indices=torch.tensor(sorted(i for i in keep if i<size))
    encode_cold(state,key,indices)
    for k in list(state):
        if '.word_embeddings.weight' in k:state[k]=state[k].index_select(0,indices)
    state['_retained_token_ids']=indices.int()
    state['_vocab_size_and_unk']=torch.tensor([size,tok.unk_token_id])
    save_file(state,str(target/packed.name))
    for path in src.iterdir():
        if path.suffix in ['.json','.model','.txt']:shutil.copy2(path,target/path.name)
    # Evaluate coverage after the vocabulary is frozen.
    test=pd.read_csv(root/'data/test.csv',dtype=str)
    missing=tokens(test)-set(indices.tolist())
    print(args.encoder,'rows',len(indices),'of',size,'distinct unseen test tokens',len(missing),flush=True)
if __name__=='__main__':main()
