set -eu
cd /home/ig/nto/reference/2b/overnight
if [[ -s 2B_4B_итог.ipynb && -s kaggle/portable-output/portable-package.json ]]; then
    if /home/ig/shukuku-lm/.venv/bin/python - <<'PYVERIFY'
from pathlib import Path
import hashlib, json
p=Path('deploy/2b-portable-final.zip')
m=json.loads(Path('kaggle/portable-output/portable-package.json').read_text())
if not p.exists() or p.stat().st_size != m['bytes']: raise SystemExit(1)
with p.open('rb') as f: raise SystemExit(hashlib.file_digest(f,'sha256').hexdigest() != m['sha256'])
PYVERIFY
    then exit 0; fi
fi
if systemctl --user is-active --quiet nto-2b-portable-evaluation; then exit 0; fi
if [[ ! -s kaggle/reserved-output/reserved-final.csv ]]; then
    bash reserve_final.sh --outputs-only >>kaggle/reserved-session.log 2>&1 &
fi
if [[ ! -s compact-evidence-rank-metrics.json ]]; then
    bash compact_evidence.sh --outputs-only >>kaggle/compact-session.log 2>&1 &
fi
if [[ ! -s kaggle/portable-cpu-output/mixed-metrics.json && ! -s kaggle/portable-output/portable-package.json ]]; then
    bash collect_cpu_fallback.sh >>kaggle/portable-cpu.log 2>&1 &
fi
bash portable_eval.sh >> kaggle/portable-session.log 2>&1
wait
