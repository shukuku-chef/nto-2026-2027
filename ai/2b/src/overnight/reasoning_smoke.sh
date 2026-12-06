set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while systemctl --user is-active --quiet nto-2b-event-location; do sleep 15; done
busy() {
    [[ -r /sys/class/power_supply/AC/online && $(cat /sys/class/power_supply/AC/online) == 0 ]] ||
    pgrep -f '^/home/ig/shukuku-lm/.venv/bin/python (weighted_compact|run_reserved_archive).py' >/dev/null
}
out=checks/structured-constrained.jsonl
while true; do
    while busy; do sleep 15; done
    done_count=0
    if [[ -f "$out" ]]; then done_count=$(wc -l < "$out"); fi
    if [[ "$done_count" -ge 12 ]]; then break; fi
    "$py" kaggle/reasoning/reason.py --local "$PWD" --limit "$((12-done_count))" &
    pid=$!
    paused=false
    while kill -0 "$pid" 2>/dev/null; do
        if busy; then kill "$pid" 2>/dev/null || true; paused=true; break; fi
        sleep 6
    done
    if [[ "$paused" == true ]]; then wait "$pid" || true; continue; fi
    wait "$pid"
    break
done
"$py" - <<'PY'
from pathlib import Path
import json
rows=[json.loads(s) for s in Path('checks/structured-constrained.jsonl').read_text().splitlines()]
valid=[r for r in rows if r['result']]
print(len(valid), 'parsed out of',len(rows),'calculator calls',sum(r['result'][2] for r in valid))
assert len(rows)==12 and len(valid)>=8
PY
