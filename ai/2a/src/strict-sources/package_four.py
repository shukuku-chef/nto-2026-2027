"""Package the four-network, single-environment run with the original offline weights."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import hashlib
import json
import shutil
import os

src=Path(__file__).resolve().parent
stage=src.parent
old_package=stage/'strict-run-1/one-t4-offline.zip'
out=stage/'strict-run-2'
out.mkdir(exist_ok=True)
base=json.loads((src/'selected.json').read_text())['2a']
with ZipFile(old_package) as baseline:
    strict_recipe=json.loads(baseline.read('selected.json'))['2a']
    # The benchmark used one Kaggle Python environment throughout.
    for step in base['steps']:
        step['engine']='kaggle'
        step['env']={**strict_recipe['steps'][1]['env'],**step.get('env',{})}
    code=sorted(p.name for p in (src/'run-2').glob('*.py'))
    base['code']=code
    base['weight_sources']={}
    manifest={}
    files={}
    for name in code:
        content=(src/'run-2'/name).read_bytes()
        if name in ('consistent_verify.py','align_encoder.py'):
            # Only relocate development checkpoints. The forward and training paths stay identical.
            content=content.replace(b"'/kaggle/working/extra-trained'",b"root/'trained-extra'")
        files['2a/'+name]=content
        manifest[name]=hashlib.sha256(content).hexdigest()
    files['selected.json']=(json.dumps({'2a':base},indent=2)+'\n').encode()
    files['requirements.txt']=baseline.read('requirements.txt')
    files['reproduce.py']=baseline.read('reproduce.py')
    files['validate.py']=baseline.read('validate.py')
    files['RUN.txt']=('Поместите исходные train.csv, test.csv и sample_submission.csv в 2a/data. '
        'В окружении Python 3.13.16 из requirements.txt запустите python reproduce.py 2a. '
        'Все шаги используют одно окружение, одну NVIDIA T4 и локальные исходные веса. '
        'Выходной CSV сохраняется в созданной подпапке runs. '
        'Полный замер времени этой четырёхсетевой версии ведётся отдельно.\n').encode()
    def info(name):
        entry=ZipInfo(name,(2026,1,1,0,0,0))
        entry.compress_type=ZIP_DEFLATED
        return entry
    with NamedTemporaryFile(dir=out,delete=False) as temporary:
        tmp=Path(temporary.name)
    try:
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
            for name,content in sorted(files.items()):
                z.writestr(info(name),content)
            for n in baseline.namelist():
                if '/weights/' not in n and '/modern-weights/' not in n:continue
                with baseline.open(n) as inp,z.open(info(n),'w') as dest:
                    shutil.copyfileobj(inp,dest,length=1<<20)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError('damaged archive')
            assert set('2a/'+name for name in code)<=set(z.namelist())
            for name in base['weights']:
                assert any(n.startswith('2a/'+name+'/') for n in z.namelist())
            for step in base['steps']:
                assert '2a/'+step['args'][0] in z.namelist()
        assert 0<tmp.stat().st_size<=200_000_000
        path=out/'one-t4-four-offline.zip';os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
with path.open('rb') as stream:
    metadata={'bytes':path.stat().st_size,'sha256':hashlib.file_digest(stream,'sha256').hexdigest(),'source_sha256':manifest}
(out/'four-package.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(metadata['bytes'],metadata['sha256'])
