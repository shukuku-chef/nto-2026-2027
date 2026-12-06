"""Apply the previous submission's frozen answer policy to the saved train generations."""
from pathlib import Path
import runpy
import sys
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
base=here.parent
pilot=base/'colab/pilot/hybrid-qwen-train.csv'
sys.argv=['combine.py','--reader-train',str(pilot),'--reader-test',str(base/'colab/hybrid-qwen-test.csv'),
          '--base-dir',str(base/'colab'),'--arithmetic-dir',str(base),'--output',str(here/'previous-replay.csv')]
helper=runpy.run_path(str(base/'combine.py'))
assert (here/'previous-replay.csv').read_bytes()==(base/'qwen-arithmetic.csv').read_bytes()
raw=pd.read_json(base/'colab/paused/hybrid-qwen-train.jsonl',lines=True,dtype=False)
reader=here/'previous-raw.csv'
raw[['qid','answer','evidence']].to_csv(reader,index=False)
q,frames=helper['candidates']('train',reader)
selection=helper['selection']
if selection=='format':
    choices=helper['best_by_format'](np.arange(len(helper['q'])),q.answer_format.to_numpy())
else:
    choices=np.full(len(q),selection)
result=helper['assemble'](frames,choices)
# Reuse cross-fitted predictions when the old pilot supplied the policy's fitting data.
pilot_cv=helper['read'](base/'qwen-arithmetic-oof.csv')
result.loc[pilot_cv.index]=pilot_cv.loc[:,result.columns]
result.to_csv(here/'previous-235-oof.csv')
result.drop(index=pilot_cv.index).to_csv(here/'previous-unseen-oof.csv')
