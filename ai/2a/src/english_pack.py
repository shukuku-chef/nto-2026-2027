"""Prepare English MNLI/FEVER/ANLI weights for the offline translation-and-verification pipeline."""
from pathlib import Path
import shutil,zipfile
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import AutoTokenizer
root=Path(__file__).resolve().parent;source=root/'english-source';dest=root/'english-weights';dest.mkdir(exist_ok=True)
snapshot_download('MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli',revision='6f5cf0a2b59cabb106aca4c287eed12e357e90eb',local_dir=str(source),allow_patterns=['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','spm.model','added_tokens.json'])
torch.set_num_threads(2)
tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
out={}
with safe_open(source/'model.safetensors',framework='pt') as f:
    for name in f.keys():
        t=f.get_slice(name);shape=t.get_shape()
        if len(shape)!=2 or shape[1]%64:
            out[name]=f.get_tensor(name).half();continue
        codes=[];scales=[];embed=name.endswith('word_embeddings.weight')
        if embed:
            ids=torch.tensor(sorted(set(range(min(40000,shape[0])))|{i for i in tok.all_special_ids if i<shape[0]}))
            hot=torch.zeros(shape[0],dtype=torch.bool);hot[ids]=True;signs=[];means=[]
        for lo in range(0,shape[0],256):
            block=t[lo:lo+256]
            if embed:
                keep=hot[lo:lo+len(block)]
                cold=block[~keep].float()
                bit=(cold>0).to(torch.uint8).reshape(len(cold),shape[1]//8,8)
                signs.append(sum(bit[:,:,k]<<k for k in range(8)));means.append(cold.abs().mean(1).half());block=block[keep]
            if not len(block):continue
            g=block.float().reshape(-1,64);s=g.abs().amax(1,keepdim=True).clamp_min(1e-8)/7
            q=((g/s).round().clamp(-7,7)+8).to(torch.uint8)
            codes.append(((q[:,::2]<<4)|q[:,1::2]).reshape(len(block),-1));scales.append(s.reshape(len(block),-1).half())
        out[name]=torch.cat(codes);out[name+'.scale4']=torch.cat(scales)
        if embed:
            out['_retained_token_ids']=ids.int();out['_vocab_size_and_unk']=torch.tensor([shape[0],tok.unk_token_id]);out['_cold_embeddings']=torch.cat(signs);out['_cold_means']=torch.cat(means)
save_file(out,str(dest/'english-int4.safetensors'))
for p in source.iterdir():
    if p.suffix in ('.json','.model'):shutil.copy2(p,dest/p.name)
with zipfile.ZipFile(root/'english-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in dest.iterdir():z.write(p,'english-weights/'+p.name)
print('English archive bytes',(root/'english-offline.zip').stat().st_size,flush=True)
