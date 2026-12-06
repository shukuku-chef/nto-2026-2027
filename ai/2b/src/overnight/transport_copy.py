"""Store the original Kaggle upload losslessly, referring to its existing 2B weights."""
from pathlib import Path
import hashlib
import json
import shutil
import struct
import sys
import zipfile

root=Path(__file__).resolve().parent
upload=root/'kaggle/input/reader.zip'
weights=root.parent/'qwen-nf4/model.safetensors'
folder=root/'kaggle/input-transport'
folder.mkdir(exist_ok=True)
prefix,suffix=folder/'prefix.bin',folder/'suffix.bin'
manifest=folder/'layout.json'
def hash_stream(paths):
    digest=hashlib.sha256()
    for path in paths:
        with path.open('rb') as f:
            while data:=f.read(4<<20):digest.update(data)
    return digest.hexdigest()
def save():
    with zipfile.ZipFile(upload) as z:
        info=z.getinfo('qwen-nf4/model.safetensors')
        assert info.compress_type==zipfile.ZIP_STORED and info.file_size==weights.stat().st_size
    with upload.open('rb') as f:
        f.seek(info.header_offset+26)
        a,b=struct.unpack('<HH',f.read(4))
        start=info.header_offset+30+a+b
        f.seek(0)
        prefix.write_bytes(f.read(start))
        f.seek(start+info.file_size)
        with suffix.open('wb') as out:shutil.copyfileobj(f,out)
    expected=hash_stream([upload])
    assert hash_stream([prefix,weights,suffix])==expected
    manifest.write_text(json.dumps({'sha256':expected,'bytes':upload.stat().st_size,'parts':[str(p.relative_to(root.parent)) for p in (prefix,weights,suffix)]},indent=2))
    print('Verified exact recovery of the private upload',expected,flush=True)
def restore():
    spec=json.loads(manifest.read_text())
    tmp=upload.with_suffix('.restore')
    with tmp.open('wb') as out:
        for path in (prefix,weights,suffix):
            with path.open('rb') as f:shutil.copyfileobj(f,out)
    assert tmp.stat().st_size==spec['bytes'] and hash_stream([tmp])==spec['sha256']
    tmp.replace(upload)
if __name__=='__main__':
    if sys.argv[1]=='restore':restore()
    elif sys.argv[1]=='deduplicate':
        if upload.exists():
            save()
            upload.unlink()
    else:raise ValueError(sys.argv[1])
