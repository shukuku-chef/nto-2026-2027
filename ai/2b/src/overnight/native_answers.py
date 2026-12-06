"""Read the selected posts with the trained 4B adapter on fresh question IDs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import pandas as pd
from adapt4_data import prompt,parse
from compare import read
from local_gguf import chat

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import submission
parser=argparse.ArgumentParser()
parser.add_argument('model',type=Path)
parser.add_argument('adapter',type=Path)
parser.add_argument('--server',required=True)
args=parser.parse_args()
q=read(root/'data/test.csv')
posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
base=read(root/'grounded-support.csv')
ranks=json.loads((root/'grounded-ranks.json').read_text())
other=[read(root/f'{s}.csv') for s in ('program','quantities','witness')]
with tempfile.TemporaryDirectory(prefix='nto-gguf-') as tmp:
    sock=str(Path(tmp)/'reader.sock')
    command=[args.server,'-m',str(args.model),'--lora',str(args.adapter),'--host',sock,'--offline','--no-webui',
             '--cache-ram','0','--ctx-checkpoints','0','--no-cache-idle-slots','--no-cache-prompt',
             '-ngl','99','-np','2','-c','8192','-b','256','-ub','128','-t','2','-fa','on']
    process=subprocess.Popen(command,stdout=sys.stderr,stderr=sys.stderr)
    try:
        for attempt in range(120):
            if process.poll() is not None:raise RuntimeError('llama-server exited during startup')
            if subprocess.run(['curl','-sf','--unix-socket',sock,'http://localhost/health'],stdout=subprocess.DEVNULL).returncode==0:break
            time.sleep(1)
        else:raise TimeoutError('llama-server startup')
        def answer(i):
            r=q.loc[i]
            ids=base.at[i,'evidence'].split()
            docs=[(str(posts.at[int(j),'date']),posts.at[int(j),'text']) for j in ids]
            assert all(d<=r.asked_at for d,_ in docs)
            choices=[]
            if i in ranks:choices=list(dict.fromkeys([a for a,_ in ranks[i][:6]]+[f.at[i,'answer'] for f in other]))
            payload=dict(messages=prompt(r,docs,choices),temperature=0,seed=42,max_tokens=25,chat_template_kwargs={'enable_thinking':False})
            a,e=parse(chat(sock,payload),r,ids,base.at[i,'answer'],submission.valid_answer)
            return i,a,e
        with ThreadPoolExecutor(2) as pool:out=list(pool.map(answer,q.index))
        pd.DataFrame(out,columns=['qid','answer','evidence']).to_csv(root/'answers.csv',index=False)
    finally:
        process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
