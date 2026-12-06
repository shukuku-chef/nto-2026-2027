"""Archive an optional development checkpoint from a completed inference epoch."""
from pathlib import Path
import hashlib
import json
from safetensors.torch import save_model

def save_development_checkpoint(model,name,destination):
    folder=Path(destination)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.safetensors')
    if path.exists():return
    temp=path.with_suffix('.partial')
    save_model(model,temp)
    with temp.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    temp.replace(path)
    meta={'file':path.name,'bytes':path.stat().st_size,'sha256':digest}
    manifest=folder/(name+'.json')
    pending=manifest.with_suffix('.tmp')
    pending.write_text(json.dumps(meta,indent=2))
    pending.replace(manifest)
