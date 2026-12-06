set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
kernel=shukuku/nto-2b-archive-word-rows
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/word-rows-output --force || true
        exit 1
    fi
    sleep 30
done
kaggle kernels output "$kernel" -p kaggle/word-rows-output --force
while [[ ! -s nf4-compact/vocabulary-expanded.json ]]; do sleep 5; done
OPENBLAS_NUM_THREADS=1 "$py" install_archive_vocabulary.py
systemctl --user stop nto-2b-evaluate-training-precision
python - <<'PY'
from pathlib import Path
import json,os
b=Path('nf4-compact')
src=Path('kaggle/word-rows-output')
archive=b/'canonical-exact'
archive.mkdir()
for p in [*b.glob('rich-*.jsonl'),b/'eval.log']:
    p.rename(archive/p.name)
for dst,name in [('model/part-1-0000.safetensors','text-rows.safetensors'),('model/config.json','config.json'),
                 ('vocabulary.json','vocabulary.json'),('embedding.npz','embedding.npz'),('embedding-runtime.safetensors','text-rows.safetensors')]:
    p=b/dst
    p.rename(archive/p.name)
    os.link(src/name,p)
p=b/'model/model.safetensors.index.json'
index=json.loads(p.read_text())
index['metadata']['total_size']=sum(f.stat().st_size for f in p.parent.glob('*.safetensors'))
p.write_text(json.dumps(index))
PY
systemd-run --user --unit=nto-2b-evaluate-training-precision --working-directory="$PWD" --property=MemoryMax=3200M bash -c 'exec bash evaluate_restricted.sh >nf4-compact/eval.log 2>&1'
