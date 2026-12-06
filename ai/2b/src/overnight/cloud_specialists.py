"""Resume the 2B experiments with the private Kaggle notebook inputs."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    inputs=Path('/kaggle/input')
    output=Path('/kaggle/working')
    work=Path('/kaggle/temp/nto-specialists')
    work.mkdir(parents=True,exist_ok=True)
    fresh=next(inputs.rglob('specialists-input.json')).parent
    previous=next(inputs.rglob('portable-evaluation.json')).parent
    production=next(inputs.rglob('portable-production.json')).parent
    for folder in (previous,production,fresh):
        shutil.copytree(folder/'reference',work/'reference',dirs_exist_ok=True)
    stage=work/'reference/2b/overnight'
    data=next(inputs.rglob('qwen-nf4')).parent/'data'
    (stage/'data').symlink_to(data)
    (stage.parent/'data').symlink_to(data)
    compact=stage/'nf4-compact'
    model=compact/'model'
    remote=next(inputs.rglob('compact-weights'))
    local_index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    remote_index=json.loads((remote/'model.safetensors.index.json').read_text())['weight_map']
    assert set(local_index)==set(remote_index)
    for key,name in local_index.items():
        path=model/name
        if not path.exists():
            path.symlink_to(remote/remote_index[key])
        assert path.resolve()==(remote/remote_index[key]).resolve()
    vocab=next(p for p in inputs.rglob('vocabulary.json') if (p.parent/'text-rows.safetensors').exists())
    shutil.copyfile(vocab,compact/'vocabulary.json')
    (compact/'runtime-model').symlink_to(model)
    adapted=next(inputs.rglob('four-adapter-0')).parent
    (stage/'kaggle/four-output').symlink_to(adapted)
    wheel=next(inputs.rglob('bitsandbytes*.whl'))
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
    run_tasks(stage,data,adapted,output)


def run_tasks(stage,data,adapted,output,teacher_path=None):
    output.mkdir(parents=True,exist_ok=True)
    compact=stage/'nf4-compact'
    sys.path[:0]=[str(stage),str(data)]
    from compare import read, score
    from restricted_reader import adapt_weights
    import pandas as pd
    import submission
    import torch

    candidates=stage/'numeric-candidates.json'
    with gzip.open(stage/'checks/numeric-choice-event-candidates.json.gz','rb') as src,candidates.open('wb') as dst:
        shutil.copyfileobj(src,dst)
    yesno=output/'yesno'
    shutil.copytree(stage/'precomputed-yesno',yesno,dirs_exist_ok=True)
    raw=teacher_path or stage/'checks/colab-teach48-prefix-38.jsonl'
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')

    def run(name,*args,device=0):
        command=[sys.executable,'-u',str(stage/(name+'.py')),*map(str,args)]
        result=subprocess.run(command,cwd=stage,env=dict(env,CUDA_VISIBLE_DEVICES=str(device)),check=True)
        return result.returncode

    def numeric(device):
        adapt_weights(adapted/'four-adapter-0',compact/'adapter-0')
        run('train_numeric_choice',0,'--candidates',candidates,'--output',output/'numeric',device=device)

    def binary(device):
        for fold in (3,4):
            adapt_weights(adapted/f'four-adapter-{fold}',compact/f'adapter-{fold}')
        run('train_yesno_pointer',3,'--dated',stage/'checks/dated-search-lists.json','--output',yesno,device=device)
        run('select_yesno_pointer',yesno,device=device)
        archive=stage/'numeric-archive-oof.csv'
        held_path=yesno/'yesno-guarded-oof.csv'
        gold=score.load_gold([str(data/'train.csv')])
        original=read(archive)
        new=read(held_path)
        confirm={qid for k in (2,3) for qid in json.loads((adapted/f'four-ids-{k}.json').read_text())}
        def metric(frame,only):
            return score.total([score.score_item(g,{'answer':frame.at[g['id'],'answer'],
                                'evidence':frame.at[g['id'],'evidence'].split()})
                                for g in gold if only is None or g['id'] in only and g['answer_format']=='yesno'])
        before,after=metric(original,None),metric(new,None)
        independent_old,independent_new=metric(original,confirm),metric(new,confirm)
        report={'before':before,'after':after,'held_before':independent_old,'held_after':independent_new}
        (output/'yesno-metrics.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)
        if after<=before or independent_new<=independent_old:
            return
        run('train_yesno_pointer',4,'--dated',stage/'checks/dated-search-lists.json','--output',yesno,device=device)
        run('select_yesno_pointer',yesno,'--folds',0,1,2,3,4,device=device)
        csv=yesno/'yesno-guarded.csv'
        dates=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id']).set_index('post_id').date
        q=read(data/'test.csv')
        df=read(csv)
        assert df.index.equals(read(data/'sample_submission.csv').index)
        assert not submission.validate_rows(submission.read_csv(csv,['qid','answer','evidence'],exact=True),
                submission.read_csv(data/'test.csv',['qid','answer_format']),set(dates.index))
        assert all(str(dates.at[int(p)])<=q.at[qid,'asked_at'] for qid,row in df.iterrows() for p in row.evidence.split())
        print('Validated all 400 rows and publication dates',flush=True)

    if raw.exists():
        run('verify_moe_teaching','--batch',stage/'checks/nto2b-moe-teach48-fixed.zip','--records',raw,
            '--output',output/'teacher-programs.json','--answers',output/'teacher-answers.json')
    count=torch.cuda.device_count()
    print('Cloud GPUs',count,flush=True)
    if count>=2:
        with ThreadPoolExecutor(2) as pool:
            jobs=(pool.submit(binary,0),pool.submit(numeric,1))
            for job in jobs:
                job.result()
    else:
        assert count==1
        binary(0)
        numeric(0)


if __name__=='__main__':
    main()
