from pathlib import Path
import numpy as np
from safetensors import safe_open
from checkpoint_difference import pack,unpack
root=Path(__file__).resolve().parent
cloud=root.parent.parent/'cloud-kaggle/2b'
base=root.parent/'e5-fp16/model.safetensors'
folder=root/'deploy/components'
for p in [*sorted(cloud.glob('dense-query-epoch*.safetensors')),cloud/'cross-tuned.safetensors',*sorted(root.glob('proof-epoch-*.safetensors'))]:
    diff=folder/(p.name+'.npz')
    tmp=folder/('restore-'+p.name)
    pack(p,base,diff)
    unpack(diff,base,tmp)
    with safe_open(p,framework='np') as a,safe_open(tmp,framework='np') as b:
        assert set(a.keys())==set(b.keys()) and all(np.array_equal(a.get_tensor(k).view('u1'),b.get_tensor(k).view('u1')) for k in a.keys())
    tmp.unlink()
    print(p.name,p.stat().st_size,diff.stat().st_size,flush=True)
