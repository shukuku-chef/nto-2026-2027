"""Store an FP16 pointer adapter as a bytewise delta from the bundled adapter."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

WEIGHTS='adapter_model.safetensors'
CONFIG='adapter_config.json'


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fp16(array):
    return np.asarray(array,dtype='<f2',order='C')


def pack(base,updated,output):
    original=load_file(base/WEIGHTS)
    target=load_file(updated/WEIGHTS)
    if original.keys()!=target.keys():
        raise ValueError('Adapter tensor keys differ')
    keys=sorted(original)
    blob={'meta':np.frombuffer(json.dumps({
        'base_sha256':checksum(base/WEIGHTS),'keys':keys,
        'config':json.loads((updated/CONFIG).read_text()),
    }).encode(),dtype=np.uint8)}
    for i,name in enumerate(keys):
        x,y=map(fp16,(original[name],target[name]))
        if x.shape!=y.shape:
            raise ValueError(f'Adapter tensor shape differs for {name}')
        raw=np.bitwise_xor(x.view(np.uint16),y.view(np.uint16))
        blob[f'delta_{i}']=raw.view(np.uint8).reshape(-1,2).T.copy()
    np.savez_compressed(output,**blob)
    print(output.stat().st_size,'packed bytes',flush=True)


def restore(base,packed,output):
    original=load_file(base/WEIGHTS)
    with np.load(packed,allow_pickle=False) as archive:
        meta=json.loads(archive['meta'].tobytes())
        if checksum(base/WEIGHTS)!=meta['base_sha256'] or sorted(original)!=meta['keys']:
            raise ValueError('This delta was created for a different base adapter')
        target={}
        for i,name in enumerate(meta['keys']):
            x=fp16(original[name])
            raw=np.ascontiguousarray(archive[f'delta_{i}'].T).view(np.uint16).reshape(x.shape)
            target[name]=np.bitwise_xor(x.view(np.uint16),raw).view(np.float16)
    output.mkdir(parents=True,exist_ok=False)
    save_file(target,output/WEIGHTS)
    (output/CONFIG).write_text(json.dumps(meta['config'],indent=2))


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='operation',required=True)
    encoder=sub.add_parser('pack')
    encoder.add_argument('base',type=Path)
    encoder.add_argument('updated',type=Path)
    encoder.add_argument('output',type=Path)
    decoder=sub.add_parser('restore')
    decoder.add_argument('base',type=Path)
    decoder.add_argument('packed',type=Path)
    decoder.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.operation=='pack':
        pack(args.base,args.updated,args.output)
    else:
        restore(args.base,args.packed,args.output)


if __name__=='__main__':
    main()
