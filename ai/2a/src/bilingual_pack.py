"""Repackage the pinned DeepPavlov Russian/English NLI initialization for offline training."""
from pathlib import Path
import shutil
import zipfile
import torch
from safetensors.torch import save_file

root=Path(__file__).resolve().parent
source=root/'bilingual-source'
target=root/'bilingual-weights'
target.mkdir(exist_ok=True)
torch.set_num_threads(2)
try:
    tensors=torch.load(source/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)
except RuntimeError as exc:
    if 'mmap' not in str(exc):raise
    tensors=torch.load(source/'pytorch_model.bin',map_location='cpu',weights_only=True)
packed={}
for name in list(tensors):
    t=tensors.pop(name)
    if t.ndim!=2 or t.shape[1]%64 or not t.is_floating_point():
        packed[name]=t.half() if t.is_floating_point() else t
        continue
    blocks=[];scales=[]
    for block in t.split(256):
        x=block.float().reshape(-1,64)
        scale=x.abs().amax(1,keepdim=True).clamp_min(1e-8)/7
        for _ in range(2):
            q=(x/scale).round().clamp(-7,7)
            scale=((x*q).sum(1,keepdim=True)/q.square().sum(1,keepdim=True).clamp_min(1)).clamp_min(1e-8)
        q=((x/scale).round().clamp(-7,7)+8).to(torch.uint8)
        blocks.append(((q[:,::2]<<4)|q[:,1::2]).reshape(len(block),-1))
        scales.append(scale.reshape(len(block),-1).half())
    packed[name]=torch.cat(blocks);packed[name+'.scale4']=torch.cat(scales)
save_file(packed,str(target/'bilingual-int4.safetensors'))
for path in source.iterdir():
    if path.suffix in ('.json','.model'):shutil.copy2(path,target/path.name)
with zipfile.ZipFile(root/'bilingual-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in target.iterdir():z.write(path,'bilingual-weights/'+path.name)
size=(root/'bilingual-offline.zip').stat().st_size
print('bilingual archive bytes',size,flush=True)
assert size<199500000
