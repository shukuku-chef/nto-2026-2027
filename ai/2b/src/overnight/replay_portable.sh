set -eu
while true; do
    wheel=$(kaggle kernels status shukuku/nto-2b-ort-offline-wheel 2>&1 || true)
    if [[ "${wheel,,}" == *complete* ]]; then
        python - <<'PY'
from pathlib import Path
import json
p=Path('kaggle/replay-portable/kernel-metadata.json')
m=json.loads(p.read_text())
m['dataset_sources']=[s for s in m['dataset_sources'] if s!='shukuku/nto-private-ort-inference']
if 'shukuku/nto-2b-ort-offline-wheel' not in m['kernel_sources']:m['kernel_sources'].append('shukuku/nto-2b-ort-offline-wheel')
p.write_text(json.dumps(m,indent=2))
PY
        break
    fi
    if kaggle datasets status shukuku/nto-private-ort-inference 2>/dev/null | grep -iq ready; then break; fi
    sleep 20
done
bash gpu_launch.sh kaggle/replay-portable 25000
kernel=shukuku/nto-2b-portable-replay
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/replay-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/replay-output --force
py=/home/ig/shukuku-lm/.venv/bin/python
"$py" data/submission.py kaggle/replay-output/cold-archive.csv --questions data/test.csv --corpus data/corpus.parquet
"$py" - <<'PY'
import json,pandas as pd
from pathlib import Path
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
base=Path('kaggle/portable-output')
m=json.loads((base/'portable-package.json').read_text())
r=json.loads(Path('kaggle/replay-output/cold-archive.json').read_text())
a=read('kaggle/replay-output/cold-archive.csv')
b=read(base/(m['candidate']+'.csv'))
q=read('data/test.csv')
dates=pd.read_parquet('data/corpus.parquet',columns=['post_id','date']).set_index('post_id').date
assert a.index.equals(b.index) and a.index.equals(q.index) and len(a)==400
assert all(str(dates.at[int(v)])<=q.at[i,'asked_at'] for i,row in a.iterrows() for v in row.evidence.split())
assert r['seconds']<21600 and r['peak_rss_bytes']<12000000000
r.update(m,rows=len(a),same_answers=int((a.answer==b.answer).sum()),same_evidence=int((a.evidence==b.evidence).sum()))
(base/'portable-runtime.json').write_text(json.dumps(r,indent=2))
print(r)
PY
"$py" finish_cloud_notebook.py
