set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
until grep -qi 'successfully pushed' kaggle/restricted-cold.log kaggle/portable-session.log; do sleep 35; done
bash gpu_launch.sh kaggle/weighted-four 21600
kernel=shukuku/nto-2b-weighted-archive-reader
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/weighted-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/weighted-output --force
"$py" - <<'PY'
from pathlib import Path
import pandas as pd,sys,json
sys.path.insert(0,'data')
import score
p=Path('kaggle/weighted-output')
parts=[]
for k in range(4):
    df=pd.read_csv(p/f'four-nf4-{k}.csv',dtype=str,keep_default_na=False).set_index('qid')
    assert set(df.index)==set(json.loads(Path(f'kaggle/four-output/four-ids-{k}.json').read_text()))
    parts.append(df)
out=p/'weighted-oof.csv'
oof=pd.concat(parts)
assert len(oof)==800 and oof.index.is_unique
oof.to_csv(out)
report=score.run(str(out),['data/train.csv'])[1]
(p/'weighted-metrics.json').write_text(json.dumps(report,indent=2))
print('original precision',report['S'])
PY
