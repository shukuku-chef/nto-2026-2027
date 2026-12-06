"""Refit the three-reading selector with 94 stories withheld from the whole pipeline."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import pandas as pd
from compare import read,compare
from restricted_reader import adapt_weights,generate_rows,add_calculations,update_evidence

root=Path(__file__).resolve().parent
data=root/'data'
compact=root/'nf4-compact'
job=root/'kaggle/restricted-holdout-output'
stage=root/'isolated-fold/reference/2b/overnight'
fit,held=[read(stage/'data'/f'{s}.csv') for s in ('train','test')]
assert 'answer' not in held and len(fit)==600 and len(held)==200
q=pd.concat([fit,held])
for name in ('four_stack','support','value_features','evidence_rank','explanations','quantities','number_words'):
    shutil.copyfile(root/f'{name}.py',stage/f'{name}.py')
def run(name,*args):
    subprocess.run([sys.executable,name+'.py',*args],cwd=stage,check=True)
run('explanations')
kept=json.loads((compact/'vocabulary.json').read_text())['ids']
sys.path.insert(0,str(data))
import score
report={}
readers=[]
for view in range(3):
    suffix=f'-v{view}' if view else ''
    name='restricted4'+suffix
    catalogue=json.loads((job/'reserved-catalogue.json').read_text())
    if view==1:add_calculations(catalogue,json.loads((stage/'arithmetic-hints.json').read_text()))
    if view==2:update_evidence(catalogue,pd.concat([read(stage/('restricted-rank'+s+'.csv')) for s in ('-oof','')]))
    parts=[]
    confidence={}
    for k in range(5):
        adapter=job/f'text-adapter-{k}'
        adapt_weights(job/f'four-adapter-{k}',adapter)
        ids=json.loads((job/f'four-ids-{k}.json').read_text())
        records=job/f'reserved{suffix}-{k}.jsonl'
        generate_rows(q,catalogue,ids,compact/'runtime-model',adapter,compact/'tokenizer',kept,records,view=view)
        frame=pd.DataFrame(json.loads(s) for s in records.read_text().splitlines()).set_index('qid')
        assert frame.index.is_unique and set(frame.index)==set(ids)
        confidence.update(frame[['confidence','margin']].to_dict('index'))
        if k==4:
            assert set(ids)==set(held.index)
            frame.loc[held.index,['answer','evidence']].to_csv(stage/(name+'.csv'))
        else:parts.append(frame)
    oof=pd.concat(parts)
    assert oof.index.is_unique and set(oof.index)==set(fit.index)
    oof.loc[fit.index,['answer','evidence']].to_csv(stage/(name+'-oof.csv'))
    (stage/(name+'-confidence.json')).write_text(json.dumps(confidence))
    readers.append(name)
    prefix='restricted-pair' if not view else f'restricted-views-{view}'
    dest='restricted-rank' if not view else prefix+'-ranked'
    run('four_stack','--pairwise',*(['--confidence'] if view else []),prefix,*readers)
    run('support',prefix,dest,'--reader-evidence','restricted4','--rank-docs')
    for candidate in (name,dest):
        out=job/f'reserved-{candidate}.csv'
        shutil.copyfile(stage/f'{candidate}.csv',out)
        report[candidate]=score.run(str(out),[str(data/'train.csv')],subset=True)[1]
        compare(root/f'kaggle/portable-output/{candidate}-oof.csv',out)
    (job/'reserved-compact-metrics.json').write_text(json.dumps(report,indent=2))

# Compare evidence rules on the same withheld answers and stories.
for name,flags in [('three-source-evidence',[]),('three-source-metric',['--metric-weights'])]:
    run('support','restricted-views-2',name,'--reader-evidence','restricted4','--rank-docs',*flags,
        '--supporting-views','restricted4-v1','restricted4-v2')
    out=job/f'reserved-{name}.csv'
    shutil.copyfile(stage/f'{name}.csv',out)
    report[name]=score.run(str(out),[str(data/'train.csv')],subset=True)[1]
    compare(job/'reserved-restricted-views-2-ranked.csv',out)
    (job/'reserved-compact-metrics.json').write_text(json.dumps(report,indent=2))
