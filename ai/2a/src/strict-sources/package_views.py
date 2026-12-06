"""Build a one-T4 recipe using three evidence views of the fitted ModernBERT."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

stage=Path(__file__).resolve().parents[1]
out=stage/'strict-tta'
parser=argparse.ArgumentParser()
parser.add_argument('--five',action='store_true')
five=parser.parse_args().five
with ZipFile(stage/'strict-run-2/one-t4-four-offline.zip') as original:
    cfg=json.loads(original.read('selected.json'))
    a=cfg['2a']
    a['code'].append('tta_verified.py')
    a['csv']='modern-tta-final.csv'
    steps=a['steps']
    def step(i,*args,**env):
        return {'engine':'kaggle','args':list(args),'env':{**steps[i]['env'],**env}}
    steps[1]['env']['NTO_MODEL_EXPORT_DIR']='trained-strict'
    prefix=steps[:8]
    variants=[
        step(1,'tta_verified.py',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NTO_TTA_BATCH='4'),
        step(8,'blend_bert.py','--encoder','modern-tta','--output','modern-tta-mix'),
        step(9,'decode.py','--model','modern-tta-mix'),
        step(10,'backbone_frozen.py','modern-tta','--nli','modern-nli.npy'),
        steps[11],
    ]
    post=[
        step(22,'proper_blend.py','compact-cf-modern','modern-tta-mix-meta-frozen','compact-align-modern','consistent-mix-meta-frozen','--output','modern-tta-fit'),
        step(23,'post_crf.py','--baseline','modern-tta-fit','--encoders','bert-cf','modern-tta','align','consistent','--output','modern-tta-final'),
    ]
    a['steps']=prefix+variants+steps[13:22]+post
    body=(out/'source/tta_verified.py').read_text()
    assert original.read('2a/modern_shared.py')==(out/'source/modern_verify.py').read_bytes()
    assert original.read('2a/finetune.py')==(out/'source/finetune.py').read_bytes()
    body=body.replace('from modern_verify import','from modern_shared import')
    replace={
        '2a/tta_verified.py':body.encode(),
        'selected.json':(json.dumps(cfg,indent=2)+'\n').encode(),
        'RUN.txt':('Подготовьте Python 3.13.16 с версиями из requirements.txt, одну NVIDIA T4 и 12 GB RAM. '
            'Поместите официальные train.csv, test.csv и sample_submission.csv в 2a/data. '
            'Запустите python reproduce.py 2a. Четыре сети обучаются из исходных весов. '
            'Оценки трёх представлений для RuModernBERT вычисляются по её сохранённым эпохам 4 и 5. '
            'Эталонный CSV этого запуска сохраняется в runs. Полный замер времени версии с тремя входами ожидает проверки.\n').encode(),
    }
    if five:
        extra=json.loads((stage/'candidates/top20/five-recipe.json').read_text())['2a']
        set_steps=extra['steps'][-7:-2]
        assert [s['args'][0] for s in set_steps]==[
            'set_verify.py','blend_bert.py','decode.py','meta.py','probe_stack.py']
        for s in set_steps:
            s['engine']='kaggle'
            s['env']=dict(steps[1]['env'])
            s['env'].pop('NTO_MODEL_EXPORT_DIR',None)
        a['code'].append('set_verify.py')
        a['csv']='tta-five-final.csv'
        a['steps'][-2:]=set_steps+[
            step(22,'proper_blend.py','compact-cf-modern','modern-tta-mix-meta-frozen','compact-align-modern','consistent-mix-meta-frozen','compact-set-modern','--output','tta-five-fit'),
            step(23,'post_crf.py','--baseline','tta-five-fit','--encoders','bert-cf','modern-tta','align','consistent','set','--output','tta-five-final')]
        replace['2a/set_verify.py']=(stage/'set_verify.py').read_bytes()
        replace['selected.json']=(json.dumps(cfg,indent=2)+'\n').encode()
        replace['RUN.txt']=replace['RUN.txt'].decode().replace('Четыре сети обучаются','Пять сетей обучаются').encode()
    with NamedTemporaryFile(dir=out,delete=False) as tmp:
        pending=Path(tmp.name)
    try:
        with ZipFile(pending,'w',ZIP_DEFLATED,compresslevel=6) as dst:
            for item in original.infolist():
                if item.filename not in replace:
                    with original.open(item) as src,dst.open(item,'w') as target:
                        shutil.copyfileobj(src,target,length=1<<20)
            for name,data in replace.items():
                item=ZipInfo(name,(2026,1,1,0,0,0))
                item.compress_type=ZIP_DEFLATED
                dst.writestr(item,data)
        with ZipFile(pending) as z:
            assert z.testzip() is None and pending.stat().st_size<=200000000
            assert all('2a/'+x in z.namelist() for x in a['code'])
            assert all('2a/'+s['args'][0] in z.namelist() for s in a['steps'])
        path=out/('one-t4-five-views-offline.zip' if five else 'one-t4-views-offline.zip')
        pending.replace(path)
        with path.open('rb') as fh:digest=hashlib.file_digest(fh,'sha256').hexdigest()
        (out/('five-package.json' if five else 'package.json')).write_text(json.dumps({'bytes':path.stat().st_size,'sha256':digest,'steps':len(a['steps'])},indent=2)+'\n')
    finally:
        if pending.exists():pending.unlink()
