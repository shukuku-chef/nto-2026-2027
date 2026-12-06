"""Prepare the pinned Russian multitask T5 and tokenizer for offline use."""
from pathlib import Path
import shutil
import zipfile
import torch
from huggingface_hub import snapshot_download
from compact import pack
root=Path(__file__).resolve().parent;source=root/'reader-source';dest=root/'reader-weights'
dest.mkdir(exist_ok=True);torch.set_num_threads(2)
snapshot_download('cointegrated/rut5-base-multitask',revision='54bbd6542540528b9e99bbbe8feff7150d805588',local_dir=str(source),allow_patterns=['config.json','model.safetensors','special_tokens_map.json','spiece.model','tokenizer_config.json'])
pack(source/'model.safetensors',dest/'reader-int4.safetensors')
for name in ('config.json','special_tokens_map.json','spiece.model','tokenizer_config.json'):
    shutil.copy2(source/name,dest/name)
with zipfile.ZipFile(root/'reader-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for path in dest.iterdir():archive.write(path,'reader-weights/'+path.name)
size=(root/'reader-offline.zip').stat().st_size
print('reader archive bytes',size,flush=True)
assert size<199500000
