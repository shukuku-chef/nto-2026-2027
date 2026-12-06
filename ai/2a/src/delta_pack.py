"""Prepare small low-rank changes between public checkpoints sharing the same architecture."""
import argparse
from pathlib import Path
import shutil
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch

root=Path(__file__).resolve().parent
MODELS={
    'binary':('cointegrated/rubert-base-cased-nli-twoway','0ba52a76fdf6929b227cf0237f1bc3b2971cc8e6','bert.'),
    'search':('n-bor1sov/RuModernBERT-base-reranker-ru','46c58c8605609316d3cb9fae2aa02c72c635adae','model.'),
    'answer':('KirrAno93/rubert-base-cased-finetuned-squad','5f78f0eb7952bb312c2d41aaa25ef779b89b21eb','bert.'),
}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=MODELS)
    parser.add_argument('--rank',type=int,default=12)
    args=parser.parse_args()
    torch.manual_seed(42);torch.set_num_threads(2)
    name,revision,prefix=MODELS[args.kind]
    src=root/(args.kind+'-source');target=root/(args.kind+'-delta');target.mkdir(exist_ok=True)
    snapshot_download(name,revision=revision,local_dir=src,allow_patterns=['config.json','model.safetensors'])
    if args.kind=='search':
        reference=root/'modern-source'/'model.safetensors'
    else:
        reference=root/'weights'/'rubert-int8.safetensors'
    factors={};variance=[];normalized=[]
    with safe_open(src/'model.safetensors',framework='pt') as new,safe_open(reference,framework='pt') as old:
        old_names=set(old.keys())
        for key in new.keys():
            if key.endswith(('word_embeddings.weight','tok_embeddings.weight','position_ids')):continue
            weight=new.get_tensor(key).float()
            if key not in old_names or not key.startswith(prefix):
                # Classification and span heads keep their actual pretrained parameters.
                factors['full.'+key]=weight.half();continue
            if weight.ndim!=2 or min(weight.shape)<32 or 'position_embeddings' in key or 'token_type_embeddings' in key:
                factors['full.'+key]=weight.half();continue
            base=old.get_tensor(key).float()
            if key+'.scale' in old_names:base=base*old.get_tensor(key+'.scale')
            if weight.shape!=base.shape:raise ValueError(f'Incompatible tensor {key}')
            diff=weight-base
            energy=diff.square().sum().item()
            normalized.append(energy/max(1e-12,base.square().sum().item()))
            u,s,v=torch.svd_lowrank(diff,q=args.rank+4,niter=3)
            r=args.rank
            factors['left.'+key]=(u[:,:r]*s[:r]).contiguous().half()
            factors['right.'+key]=v[:,:r].T.contiguous().half()
            variance.append(s[:r].square().sum().item()/max(1e-12,energy))
    assert variance and all(torch.isfinite(v).all() for v in factors.values())
    save_file(factors,target/'delta.safetensors')
    shutil.copy2(src/'config.json',target/'config.json')
    print(args.kind,'size',sum(p.stat().st_size for p in target.iterdir()),'mean squared delta to base',sum(normalized)/len(normalized),'captured fraction',sum(variance)/len(variance),flush=True)
if __name__=='__main__':main()
