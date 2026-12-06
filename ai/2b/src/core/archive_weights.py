"""Write reproducible local model bundles with an exact byte-size report."""
from pathlib import Path
import zipfile,hashlib
root=Path(__file__).resolve().parent
archive=root/'reference-2b-weights.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
    for directory in ('e5-fp16','qwen-nf4'):
        for p in sorted((root/directory).glob('*')):
            if p.is_file():z.write(p,p.relative_to(root))
print('Weight ZIP bytes',archive.stat().st_size)
