"""Run the selected recipe in an isolated directory with network-free model loaders."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from validate import validate
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('stage',choices=['2a','2b'])
args=parser.parse_args()
cfg=json.loads((ROOT/'selected.json').read_text())[args.stage]
src=ROOT/args.stage
runs=ROOT/'runs';runs.mkdir(exist_ok=True)
stamp=dt.datetime.now().strftime('%Y%m%d-%H%M%S')
run=Path(tempfile.mkdtemp(prefix=args.stage+'-'+stamp+'-',dir=runs))
(run/'data').symlink_to(src/'data',target_is_directory=True)
for fn in cfg['code']:
    shutil.copy2(src/fn,run/fn)
for directory in cfg['weights']:
    actual=src/cfg.get('weight_sources',{}).get(directory,directory)
    if not actual.is_dir():actual=src/directory
    if not actual.is_dir():raise FileNotFoundError(f'Offline weights required: {actual}')
    (run/directory).symlink_to(actual,target_is_directory=True)
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONHASHSEED='42',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
print('Run directory',run,flush=True)
started=time.monotonic()
timings=[]
for step in cfg['steps']:
    before=time.monotonic()
    step_env={**env,**step.get('env',{})}
    exe=os.environ.get('NTO_'+step['engine'].upper()+'_PYTHON',sys.executable)
    command=[exe,'-u',*step['args']]
    print('Running',*step['args'],flush=True)
    with (run/'run.log').open('a') as log:
        result=subprocess.run(command,cwd=run,env=step_env,stdout=log,stderr=subprocess.STDOUT)
    timings.append({'script':step['args'][0],'seconds':round(time.monotonic()-before,3),'returncode':result.returncode})
    (run/'timings.json').write_text(json.dumps({'elapsed_seconds':round(time.monotonic()-started,3),'steps':timings},indent=2))
    if result.returncode:
        raise SystemExit(f'Step failed ({result.returncode}). See {run/"run.log"}')
file=run/cfg['csv']
validate(args.stage,file)
print('Validated',file)
