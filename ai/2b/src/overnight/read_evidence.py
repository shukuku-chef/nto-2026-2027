"""Use the compact reader to score individual sources before choosing the final five."""
import hashlib
import json
import random
import string

import numpy as np
import pandas as pd
import torch
from reader_choices import LetterReader, excerpt, root

from compare import read

questions=pd.concat([read(root/'data'/f'{part}.csv') for part in ('train','test')])
posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')

def both(stem):
    return pd.concat([read(root/(stem+s+'.csv')) for s in ('-oof','')]).loc[questions.index]

def main():
    incumbent=both('three-source-evidence')
    others=[both(s) for s in ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2','grounded-support','timeline','clauses')]
    prior=np.load(root.parent/'retrieval-candidates.npz')['idx']
    checkpoint=root/'checks/semantic-sources.jsonl'
    done={json.loads(s)['qid'] for s in checkpoint.read_text().splitlines()} if checkpoint.exists() else set()
    reader=LetterReader(13)
    with torch.inference_mode(),checkpoint.open('a') as f:
        for i,row in enumerate(questions.itertuples()):
            qid=row.Index
            if qid in done:continue
            base=incumbent.loc[qid]
            rankings=[t.evidence.iat[i].split() for t in others]
            ranked=[p for r in range(5) for ls in rankings for p in ls[r:r+1]]
            raw=[str(posts.index[j]) for j in prior[i] if j>=0 and str(posts.date.iat[j])<=row.asked_at]
            pool=list(dict.fromkeys([*base.evidence.split(),*ranked[:18],*raw[:7],*ranked,*raw]))[:12]
            scores={p:[] for p in pool}
            seed=int.from_bytes(hashlib.sha256((row.question+row.asked_at).encode()).digest()[:8],'big')
            answer=base.answer
            if row.answer_format=='choice' and answer in ('a','b','c','d'):
                options=json.loads(row.options)
                if ord(answer)-97<len(options):answer=options[ord(answer)-97]
            for turn in (0,1):
                ids=pool.copy()
                random.Random(seed+turn).shuffle(ids)
                prompt=[row.question,'На дату '+row.asked_at]
                if turn:prompt.append('Предварительный ответ: '+answer+'. Найди публикацию, где можно его проверить.')
                else:prompt.append('Какая публикация лучше всего помогает ответить на вопрос?')
                for c,p in zip(string.ascii_uppercase,ids):
                    post=posts.loc[int(p)]
                    assert str(post.date)<=row.asked_at
                    prompt.append(f'{c}. {post.date}: {excerpt(post.text,row.question+" "+answer if turn else row.question)}')
                prompt.extend([string.ascii_uppercase[len(ids)]+'. Здесь нет подходящей публикации.','Выбери одну букву.'])
                lp=reader.logits('\n'.join(prompt),len(ids)+1).tolist()
                for p,l in zip(ids,lp):
                    scores[p].append(l-lp[-1])
            f.write(json.dumps({'qid':qid,'scores':scores})+'\n')
            f.flush()

if __name__=='__main__':
    main()
