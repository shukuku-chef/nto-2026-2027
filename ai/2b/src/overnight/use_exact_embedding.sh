set -eu
while [[ ! -s nf4-compact/rich-0.jsonl || $(wc -l < nf4-compact/rich-0.jsonl) -lt 200 ]]; do sleep 5; done
systemctl --user stop nto-2b-evaluate-training-precision
python - <<'PY'
from pathlib import Path
import os
b=Path('nf4-compact')
archive=b/'canonical-four-bit'
archive.mkdir()
for p in [*b.glob('rich-*.jsonl'),b/'eval.log',b/'embedding.npz',b/'embedding-runtime.safetensors']:
    p.rename(archive/p.name)
os.link(b/'embedding-lossless.npz',b/'embedding.npz')
os.link(b/'model/part-1-0000.safetensors',b/'embedding-runtime.safetensors')
PY
systemd-run --user --unit=nto-2b-evaluate-training-precision --working-directory="$PWD" --property=MemoryMax=3200M bash -c 'exec bash evaluate_restricted.sh >nf4-compact/eval.log 2>&1'
