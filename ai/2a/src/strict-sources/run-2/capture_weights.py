"""Save a private development checkpoint without changing training or scoring."""
from pathlib import Path
import os
from safetensors.torch import save_model

def save_checkpoint(model,name):
    destination=os.getenv('NTO_MODEL_EXPORT_DIR')
    if not destination:return
    folder=Path(destination);folder.mkdir(exist_ok=True,parents=True)
    path=folder/(name+'.safetensors')
    if path.exists():return
    temp=path.with_suffix('.partial')
    save_model(model,temp)
    temp.replace(path)
