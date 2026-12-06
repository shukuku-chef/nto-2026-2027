set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/cat-runtime:/tmp/nto-a-runtime"
cp kaggle/four-output/four-training-oof.csv nf4-reference-oof.csv
cp kaggle/four-output/four-nf4-4.csv nf4-reference.csv
"$py" support.py nf4-reference nf4-reference-ranked --reader-evidence nf4-reference --rank-docs
"$py" four_stack.py --pairwise nf4-reference-choice nf4-reference
"$py" support.py nf4-reference-choice nf4-reference-pair --reader-evidence nf4-reference --rank-docs
"$py" - <<'PY'
from compare import score
import json
from pathlib import Path
out={}
for n in ('nf4-reference','nf4-reference-ranked','nf4-reference-pair'):
    m=score.run(n+'-oof.csv',['data/train.csv'])[1]
    out[n]={k:m[k] for k in ('S','level')}
Path('kaggle/four-output/diagnostic-ensemble.json').write_text(json.dumps(out,indent=2))
print(out)
PY
