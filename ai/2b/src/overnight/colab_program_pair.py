"""Compare a compact reader with and without the verified teacher examples."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def active(pid):
    process=Path(f'/proc/{pid}/stat')
    try:
        fields=process.read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except (FileNotFoundError,ProcessLookupError):
        return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--after',type=int,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    stage=root/'reference/2b/overnight'
    results=root/'results'
    target=results/'teacher-pilot'
    target.mkdir(parents=True,exist_ok=True)
    clock=active(args.after)
    if clock:
        print('Waiting for the specialist GPU job',args.after,flush=True)
    while clock and active(args.after)==clock:
        time.sleep(20)
    sys.path.insert(0,str(stage))
    compact=stage/'nf4-compact/adapter-0'
    if not (compact/'adapter_model.safetensors').exists():
        from restricted_reader import adapt_weights
        adapt_weights(stage/'kaggle/four-output/four-adapter-0',compact)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    base=[sys.executable,'-u',str(stage/'train_compact_program.py'),'0','--epochs','1',
          '--base',str(stage/'numeric-archive'),'--verify-proof']
    programs=results/'teacher-programs.json'
    answers=results/'teacher-answers.json'
    for path in (programs,answers):
        assert path.is_file() and json.loads(path.read_text())
    for name in ('control','teacher'):
        output=target/name
        extra=['--extra-targets',str(programs),'--teacher-answers',str(answers)] if name=='teacher' else []
        print('Starting',name,flush=True)
        subprocess.run([*base,'--result-dir',str(output),*extra],cwd=stage,env=env,check=True)
    from compare import compare, read, score
    held=target/'control/compact-program-0-base.csv'
    control=target/'control/compact-program-0.csv'
    teacher=target/'teacher/compact-program-0.csv'
    assert read(held).equals(read(target/'teacher/compact-program-0-base.csv'))
    for path in (control,teacher):
        assert read(path).index.equals(read(held).index)
    gold=[str(stage/'data/train.csv')]
    report={label:score.run(str(path),gold,subset=True)[1]['S']
            for label,path in (('incumbent',held),('control',control),('teacher',teacher))}
    report['held_rows']=len(read(held))
    (target/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    compare(control,teacher)


if __name__=='__main__':
    main()
