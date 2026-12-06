"""Prepare an offline Russian-to-English Marian translator for the 200 MB model budget."""
from pathlib import Path
import gc
import shutil
import tempfile
import zipfile
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
import torch
from compact import pack
root=Path(__file__).resolve().parent
src=root/'mt-source';dest=root/'mt-weights';dest.mkdir(exist_ok=True)
files=['config.json','generation_config.json','source.spm','target.spm','tokenizer_config.json','vocab.json','pytorch_model.bin']
snapshot_download('Helsinki-NLP/opus-mt-ru-en',revision='fbd6dc73284f95536648512cc21d57f19191961a',allow_patterns=files,local_dir=src)
torch.set_num_threads(2)
state=torch.load(src/'pytorch_model.bin',weights_only=True,map_location='cpu')
seen={};unique={};aliases={}
for k,t in state.items():
    marker=(t.untyped_storage().data_ptr(),t.storage_offset(),tuple(t.shape),tuple(t.stride()))
    if marker in seen:aliases[k]=seen[marker]
    else:seen[marker]=k;unique[k]=t.contiguous()
import json
(dest/'aliases.json').write_text(json.dumps(aliases))
with tempfile.TemporaryDirectory(dir=root) as tmp:
    raw=Path(tmp)/'clean.safetensors';save_file(unique,str(raw))
    del unique,state;gc.collect()
    pack(raw,dest/'marian-int4.safetensors')
for f in files[:-1]:
    if (src/f).is_file():shutil.copy2(src/f,dest/f)
with zipfile.ZipFile(root/'mt-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in dest.iterdir():z.write(p,'mt-weights/'+p.name)
print('Marian initial zip bytes',(root/'mt-offline.zip').stat().st_size,'shared aliases',len(aliases),flush=True)
