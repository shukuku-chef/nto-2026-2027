"""Generate answers from the compact NF4 bundle and freshly retrieved passages."""
from pathlib import Path
import json
import sys
import pandas as pd
from compact_embedding import unpack
from restricted_reader import generate_rows,update_evidence,add_calculations
from compare import read

root=Path(__file__).resolve().parent
bundle=Path(sys.argv[1])
model=root/'compact-model'
view=int(sys.argv[2]) if len(sys.argv)>2 else 0
name='restricted4'+(f'-v{view}' if view else '')
model.mkdir(exist_ok=True)
for f in (bundle/'restricted/model').iterdir():
    if not (model/f.name).exists():(model/f.name).symlink_to(f)
if not (model/'part-1-0000.safetensors').exists():
    unpack(bundle/'restricted/embedding.npz',model/'part-1-0000.safetensors')
q=read(root/'data/test.csv')
base=read(root/'grounded-support.csv')
rank=json.loads((root/'grounded-ranks.json').read_text())
other=[read(root/f'{x}.csv') for x in ('program','quantities','witness')]
catalogue={}
for i in q.index:
    vals=[]
    if i in rank:vals=list(dict.fromkeys([a for a,_ in rank[i][:6]]+[src.at[i,'answer'] for src in other]))
    catalogue[i]=dict(answer=base.at[i,'answer'],evidence=base.at[i,'evidence'],candidates=vals)
if view==1:add_calculations(catalogue,json.loads((root/'arithmetic-hints.json').read_text()))
if view==2:update_evidence(catalogue,read(root/'restricted-rank.csv'))
output=root/(name+'.jsonl')
generate_rows(q,catalogue,q.index,model,bundle/'restricted/adapter',bundle/'restricted/tokenizer',
              json.loads((bundle/'restricted/vocabulary.json').read_text())['ids'],output,view=view)
records=[json.loads(line) for line in output.read_text().splitlines()]
pd.DataFrame(records).set_index('qid').loc[q.index,['answer','evidence']].to_csv(root/(name+'.csv'))
prior=bundle/'training-confidence'/(name+'.json')
if prior.exists():
    scores=json.loads(prior.read_text())
    assert not scores.keys()&set(q.index)
    scores.update({r['qid']:{s:r[s] for s in ('confidence','margin')} for r in records})
    (root/(name+'-confidence.json')).write_text(json.dumps(scores))
