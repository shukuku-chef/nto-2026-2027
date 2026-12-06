"""Prepare public RuModernBERT-NLI weights at a pinned revision before offline execution."""
from pathlib import Path
import shutil, zipfile
from huggingface_hub import snapshot_download
import torch
from compact import pack

root=Path(__file__).resolve().parent
source=root/'modern-source';target=root/'modern-weights';target.mkdir(exist_ok=True)
torch.set_num_threads(2)
snapshot_download('Feudor2/rumodernbert-nli',revision='2a56d4f23712d13945b4012bdc17dcf1c4aa63df',local_dir=str(source),allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','model.safetensors'])
pack(source/'model.safetensors',target/'modern-int4.safetensors')
for name in ['config.json','tokenizer.json','tokenizer_config.json']:shutil.copy2(source/name,target/name)
with zipfile.ZipFile(root/'modern-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in target.iterdir():z.write(p,'modern-weights/'+p.name)
print('modern archive bytes',(root/'modern-offline.zip').stat().st_size,flush=True)
