"""Pack and restore the public Qwen3-0.6B initialization for offline NLI training."""
import argparse
from pathlib import Path
import shutil
import zipfile
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

root=Path(__file__).resolve().parent
levels=torch.tensor([-1.,-.57,-.30,-.09,.09,.30,.57,1.])
thresholds=(levels[:-1]+levels[1:])/2

def pack_codes(q):
    s=q.reshape(len(q),-1,8).unbind(-1)
    return torch.stack((s[0]|(s[1]<<3)|(s[2]<<6),(s[2]>>2)|(s[3]<<1)|(s[4]<<4)|(s[5]<<7),(s[5]>>1)|(s[6]<<2)|(s[7]<<5)),dim=-1).flatten(1)
def unpack_codes(data):
    a,b,c=data.reshape(len(data),-1,3).unbind(-1)
    return torch.stack((a&7,(a>>3)&7,(a>>6)|((b&1)<<2),(b>>1)&7,(b>>4)&7,(b>>7)|((c&3)<<1),(c>>2)&7,c>>5),dim=-1).flatten(1)
def quantize(t):
    x=t.float().reshape(-1,64);scale=x.abs().amax(1,keepdim=True).clamp_min(1e-10)
    for _ in range(2):
        codes=torch.bucketize(x/scale,thresholds)
        v=levels[codes];scale=((x*v).sum(1,keepdim=True)/(v*v).sum(1,keepdim=True)).clamp_min(1e-10)
    return pack_codes(codes.to(torch.uint8).reshape(len(t),-1)),scale.reshape(len(t),-1).half()
def pack():
    import csv
    src=root/'qwen-source';dest=root/'qwen-weights';dest.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    with (root/'data/train.csv').open() as inp:train=list(csv.DictReader(inp))
    docs=list(dict.fromkeys(r[k] for r in train for k in ('text','claim')))
    keep=set(range(8000))|set(tok.all_special_ids)
    for i in range(0,len(docs),128):
        keep.update(int(t) for row in tok(docs[i:i+128],add_special_tokens=False)['input_ids'] for t in row)
    out={}
    with safe_open(src/'model.safetensors',framework='pt') as f:
        for name in f.keys():
            if name.startswith('lm_head.'):continue
            key=name.removeprefix('model.')
            w=f.get_slice(name);shape=w.get_shape()
            if len(shape)!=2 or shape[1]%64:
                out[key]=f.get_tensor(name).half();continue
            emb=key=='embed_tokens.weight'
            if emb:
                idx=torch.tensor(sorted(v for v in keep if v<shape[0]))
                mask=torch.zeros(shape[0],dtype=torch.bool);mask[idx]=True
                signs=[];means=[]
            packed=[];scales=[]
            for lo in range(0,shape[0],256):
                block=w[lo:lo+256]
                if emb:
                    h=mask[lo:lo+len(block)];cold=block[~h].float()
                    bits=(cold>0).to(torch.uint8).reshape(len(cold),shape[1]//8,8)
                    signs.append(sum(bits[:,:,k]<<k for k in range(8)));means.append(cold.abs().mean(1).half());block=block[h]
                if len(block):
                    p,s=quantize(block);packed.append(p);scales.append(s)
            out[key]=torch.cat(packed);out[key+'.scale']=torch.cat(scales)
            if emb:
                out['_hot']=idx.int();out['_signs']=torch.cat(signs);out['_means']=torch.cat(means)
    save_file(out,str(dest/'model-compact.safetensors'))
    for name in ('tokenizer.json','tokenizer_config.json','config.json'):shutil.copy2(src/name,dest/name)
    with zipfile.ZipFile(root/'qwen-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in dest.iterdir():z.write(p,'qwen-weights/'+p.name)
    size=(root/'qwen-offline.zip').stat().st_size
    print('Pack bytes',size,'retained vocabulary',len(idx),flush=True)
    if size>=199500000:raise ValueError('Weight archive leaves insufficient room for code')
def restore(dest):
    out={}
    with safe_open(dest/'model-compact.safetensors',framework='pt') as f:
        keys=set(f.keys())
        for key in sorted(keys):
            if key.startswith('_') or key.endswith('.scale'):continue
            if key+'.scale' not in keys:
                out[key]=f.get_tensor(key);continue
            data=f.get_slice(key);scale=f.get_slice(key+'.scale')
            rows,packed=data.get_shape();dim=packed*8//3
            emb=key=='embed_tokens.weight'
            if emb:
                hot=f.get_tensor('_hot').long();mean=f.get_tensor('_means');signs=f.get_slice('_signs')
                size=rows+len(mean);mask=torch.ones(size,dtype=torch.bool);mask[hot]=False;cold=torch.nonzero(mask).flatten()
                full=torch.empty((size,dim),dtype=torch.float16)
                for i in range(0,len(cold),256):
                    b=signs[i:i+256];bits=torch.stack([(b>>j)&1 for j in range(8)],dim=-1).flatten(1)
                    full[cold[i:i+len(b)]]=(2*bits.half()-1)*mean[i:i+len(b),None]
            else:full=torch.empty((rows,dim),dtype=torch.float16)
            for i in range(0,rows,256):
                q=unpack_codes(data[i:i+256]);w=(levels[q.long()].reshape(len(q),-1,64)*scale[i:i+len(q),:,None]).reshape(len(q),dim).half()
                if emb:full[hot[i:i+len(q)]]=w
                else:full[i:i+len(q)]=w
            out[key]=full
    return out
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(42)
    q=torch.randint(8,(4,1024),dtype=torch.uint8)
    assert torch.equal(q,unpack_codes(pack_codes(q)))
    pack()
