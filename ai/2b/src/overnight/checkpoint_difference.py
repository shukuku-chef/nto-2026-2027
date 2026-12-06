"""Store small E5 fine-tuning changes losslessly against the shared FP16 parameters."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

def pack(checkpoint,base,target):
    arrays={}
    with safe_open(checkpoint,framework='np') as trained,safe_open(base,framework='np') as original:
        names=set(original.keys())
        for name in trained.keys():
            updated=trained.get_tensor(name)
            old=name.removeprefix('base.')
            if old in names and updated.dtype==np.float16:
                ref=original.get_tensor(old)
                if ref.dtype==updated.dtype and ref.shape==updated.shape:
                    arrays['delta/'+name]=updated.view(np.uint16)-ref.view(np.uint16)
                    continue
            arrays['raw/'+name]=updated
    np.savez_compressed(target,**arrays)

def unpack(source,base,target):
    arrays={}
    with np.load(source) as src,safe_open(base,framework='np') as original:
        for key in src.files:
            kind,name=key.split('/',1)
            t=src[key]
            if kind=='delta':
                t=(t+original.get_tensor(name.removeprefix('base.')).view(np.uint16)).view(np.float16)
            arrays[name]=t
    save_file(arrays,str(target),metadata={'format':'pt'})

if __name__=='__main__':
    import sys
    action,source,base,target=sys.argv[1:]
    {'pack':pack,'unpack':unpack}[action](Path(source),Path(base),Path(target))
