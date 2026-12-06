set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
until [[ -s deploy/restricted-package.json ]]; do
    sleep 45
done
ln -f deploy/2b-archive-nf4.zip kaggle/restricted-input/bundle.zip
kaggle datasets create -p kaggle/restricted-input
until kaggle datasets status shukuku/nto-private-archive-nf4 2>/dev/null | grep -iq ready; do sleep 45; done
until [[ -s restricted-rank-metrics.json || -s kaggle-restricted-rank-metrics.json ]]; do sleep 15; done
"$py" - <<'PY'
from pathlib import Path
import json
def score(name):
    p=Path(name+'-metrics.json')
    if not p.exists():p=Path('kaggle-'+p.name)
    report=json.loads(p.read_text())
    return report['CV'] if 'CV' in report else report['score']
source=Path('kaggle/restricted-benchmark/benchmark.py')
s=source.read_text().splitlines()
mode=['--rank-docs'] if score('restricted-rank')>=score('restricted4') else []
source.write_text('\n'.join('MODE='+repr(mode) if l.startswith('MODE=') else l for l in s)+'\n')
PY
bash gpu_launch.sh kaggle/restricted-benchmark 25200
kernel=shukuku/nto-2b-archive-cold-check
while true; do
    status=$(kaggle kernels status "$kernel" 2>&1 || true)
    echo "$(date -Is) $status"
    if [[ "${status,,}" == *complete* ]]; then break; fi
    if [[ "${status,,}" == *kernelworkerstatus.error* || "${status,,}" == *cancelled* ]]; then
        kaggle kernels output "$kernel" -p kaggle/restricted-output --force || true
        exit 1
    fi
    sleep 60
done
kaggle kernels output "$kernel" -p kaggle/restricted-output --force
"$py" data/submission.py kaggle/restricted-output/cold-archive.csv --questions data/test.csv --corpus data/corpus.parquet
