"""Collect the completed Colab trial once the browser downloads it."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('download_dir',type=Path)
parser.add_argument('--after',type=float,required=True)
args=parser.parse_args()
plan=json.loads((root/'kaggle/reasoning-input/reasoning-input.json').read_text())
expected={r['qid'] for r in plan}
while True:
    for source in sorted(args.download_dir.glob('structured-reasoning*.jsonl')):
        if source.stat().st_mtime<args.after:
            continue
        try:
            records=[json.loads(line) for line in source.read_text().splitlines()]
        except (OSError,ValueError):
            continue
        if len(records)==len(expected) and {r['qid'] for r in records}==expected:
            target=root/'checks/structured-teacher-colab.jsonl'
            shutil.copyfile(source,target)
            with target.open('rb') as f:
                print(target,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
            for reference in ('three-source-metric','token-pair-reranked'):
                subprocess.run([sys.executable,'score_reasoning.py',str(target),'--reference',reference],
                               cwd=root,check=True)
            raise SystemExit(0)
    time.sleep(40)
