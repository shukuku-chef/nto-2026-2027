"""Build the three-encoder recipe, with a paired refinement of the existing ModernBERT."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import argparse
import json
import shutil

here=Path(__file__).resolve().parent
base=here.parent/'strict-tta/one-t4-five-views-offline.zip'
parser=argparse.ArgumentParser()
parser.add_argument('--stack',action='store_true')
stack=parser.parse_args().stack
dest=here/('one-t4-paired-stack.zip' if stack else 'one-t4-strict-three-paired.zip')
with ZipFile(base) as src, ZipFile(dest.with_suffix('.tmp'),'w',ZIP_DEFLATED) as out:
    cfg=json.loads(src.read('selected.json'))
    recipe=cfg['2a']
    steps=recipe['steps']
    end=next(i for i,s in enumerate(steps) if s['args']==['consistent_verify.py'])
    recipe['steps']=steps[:end]
    default=steps[-1]['env']
    for args,extra in [
        (['paired_warm.py'],{'NTO_PAIRED_LOCAL':'1','NTO_PAIRED_CHECKPOINTS':'trained-strict'}),
        (['proper_blend.py','compact-cf-modern','modern-tta-mix-meta-frozen','compact-align-modern','--output','strict-three-views-fit'],{}),
        (['post_crf.py','--baseline','strict-three-views-fit','--encoders','bert-cf','modern-tta','align','paired-warm','--output','strict-three-paired'],{})]:
        recipe['steps'].append({'engine':'kaggle','args':args,'env':{**default,**extra}})
    if stack:
        recipe['steps']=recipe['steps'][:-2]
        commands=[
            ['blend_bert.py','--encoder','paired-warm','--output','paired-warm-mix'],
            ['decode.py','--model','paired-warm-mix'],
            ['backbone_frozen.py','paired-warm','--nli','modern-nli.npy'],
            ['proper_blend.py','compact-cf-modern','modern-tta-mix-meta-frozen','compact-align-modern','paired-warm-mix-meta-frozen','--output','paired-stack-fit'],
            ['post_crf.py','--baseline','paired-stack-fit','--encoders','bert-cf','modern-tta','align','paired-warm','--output','paired-stack']]
        for command in commands:
            recipe['steps'].append({'engine':'kaggle','args':command,'env':default.copy()})
    recipe['csv']='paired-stack.csv' if stack else 'strict-three-paired.csv'
    recipe['code'].append('paired_warm.py')
    for item in src.infolist():
        if item.filename!='selected.json':
            with src.open(item) as i,out.open(item,'w') as o:
                shutil.copyfileobj(i,o,1024*1024)
    out.write(here.parent/'paired-warm/paired_warm.py','2a/paired_warm.py')
    out.writestr('selected.json',json.dumps(cfg,indent=2))
with ZipFile(dest.with_suffix('.tmp')) as z:
    assert z.testzip() is None and dest.with_suffix('.tmp').stat().st_size<200_000_000
dest.with_suffix('.tmp').replace(dest)
print(dest.stat().st_size)
