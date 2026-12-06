"""Losslessly encode the INT8 export relative to the included FP16 checkpoint."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

def transform(data,weights,decode):
    model=onnx.load_model_from_string(data)
    tensors={t.name:t for t in model.graph.initializer}
    mapping={}
    for node in model.graph.node:
        if node.op_type=='MatMulInteger':
            name=node.name.removesuffix('/MatMul_quant').strip('/').replace('/','.')+'.weight'
            mapping[node.input[1]]=(name,True)
    with safe_open(weights,framework='np') as state:
        for name,t in tensors.items():
            if not name.endswith('_quantized'):continue
            base=name.removesuffix('_quantized')
            source,transpose=mapping.get(name,(base,False))
            if source not in state.keys():continue
            original=state.get_tensor(source)
            if transpose:original=original.T
            if list(original.shape)!=list(t.dims):continue
            scale=numpy_helper.to_array(tensors[base+'_scale'])
            zero=numpy_helper.to_array(tensors[base+'_zero_point'])
            current=numpy_helper.to_array(t)
            raw=current.view(np.uint8)
            result=np.empty_like(raw)
            limit=np.iinfo(current.dtype)
            for start in range(0,len(raw),1024):
                sl=slice(start,start+1024)
                approx=np.rint(original[sl].astype('f')/scale)+zero
                np.clip(approx,limit.min,limit.max,out=approx)
                quant=approx.astype(current.dtype).view(np.uint8)
                result[sl]=raw[sl]+quant if decode else raw[sl]-quant
            t.raw_data=result.tobytes()
    return model.SerializeToString()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['pack','unpack'])
    p.add_argument('input',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    buf=transform(a.input.read_bytes(),str(a.weights),a.action=='unpack')
    a.output.write_bytes(buf)
    print(a.action,len(buf),hashlib.sha256(buf).hexdigest())
