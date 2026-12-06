"""Re-evaluate a saved adapter on the compressed offline reader."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import sys
import pandas as pd
from compare import read
from local_gguf import chat
from adapt4_data import prompt,parse

here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import submission
parser=argparse.ArgumentParser()
parser.add_argument('fold',type=int)
parser.add_argument('--socket',required=True)
args=parser.parse_args()
fold=args.fold
q=pd.concat([read(data/f'{s}.csv') for s in ('train','test')])
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
info=json.loads((here/'four-catalogue.json').read_text())
held=json.loads((here/'kaggle/four-output'/f'four-ids-{fold}.json').read_text())
out=here/f'adapt4-{fold}.jsonl'
done={x['qid'] for x in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
def predict(qid):
    r=q.loc[qid]
    rec=info[qid]
    ids=rec['evidence'].split()
    docs=[(str(cor.at[int(j),'date']),cor.at[int(j),'text']) for j in ids]
    assert all(d<=r.asked_at for d,_ in docs)
    payload=dict(messages=prompt(r,docs,rec['candidates']),temperature=0,seed=42,
                 max_tokens=25,chat_template_kwargs={'enable_thinking':False})
    raw=chat(args.socket,payload)
    a,ev=parse(raw,r,ids,rec['answer'],submission.valid_answer)
    return dict(qid=qid,answer=a,evidence=ev)
with ThreadPoolExecutor(2) as pool,out.open('a') as f:
    for row in pool.map(predict,[k for k in held if k not in done]):
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
        f.flush()
frame=pd.read_json(out,lines=True,dtype=False).set_index('qid')
assert frame.index.is_unique and set(frame.index)==set(held)
frame.loc[held].to_csv(here/f'adapt4-{fold}.csv')
