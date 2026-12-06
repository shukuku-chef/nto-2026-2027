"""Read candidate posts and score which one dates each event in the question."""
import hashlib
import json
import random
import string

import torch
from reader_choices import LetterReader, excerpt, root

from compare import read
import pandas as pd

questions=pd.concat([read(root/'data'/f'{part}.csv') for part in ('train','test')])
posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')

pools = json.loads((root / 'interval-post-pool.json').read_text())
linked = json.loads((root / 'linked-intervals.json').read_text())
output = root / 'checks/event-locations.jsonl'

def main():
    role_posts=json.loads((root/'linked-posts.json').read_text())
    done = {json.loads(line)['qid'] for line in output.read_text().splitlines()} if output.exists() else set()
    reader=LetterReader(9)
    with torch.inference_mode(), output.open('a') as f:
        for qid, pool in pools.items():
            if qid in done:
                continue
            row = questions.loc[qid]
            extra = [pid for rec in list(linked[qid].values())[:8] for pid in rec[1:]]
            roles=role_posts[qid]
            ids = list(dict.fromkeys([*pool['ids'], *extra, *roles[0], *roles[1]]))
            seed = int.from_bytes(hashlib.sha256((row.question + row.asked_at).encode()).digest()[:8], 'big')
            random.Random(seed).shuffle(ids)
            scores = [{}, {}]
            for j in range(0,len(ids),8):
                pack = ids[j:j+8]
                for end, clause in enumerate(pool['events']):
                    target = ['начальное событие','конечное событие'][end]
                    reports = []
                    for letter, pid in zip(string.ascii_uppercase,pack):
                        post = posts.loc[pid]
                        assert str(post.date) <= row.asked_at
                        reports.append(f'{letter}. {post.date}: {excerpt(post.text, clause + " " + row.question)}')
                    none = string.ascii_uppercase[len(pack)]
                    message = '\n'.join([row.question, 'На дату ' + row.asked_at,
                        f'Найди публикацию, которая датирует {target} из вопроса: «{clause}».', *reports,
                        f'{none}. Среди этих публикаций подходящей нет.', 'Выбери одну букву.'])
                    logp=reader.logits(message,len(pack)+1).tolist()
                    scores[end].update({pid:v-logp[-1] for pid,v in zip(pack,logp)})
            f.write(json.dumps({'qid':qid, 'scores':scores})+'\n')
            f.flush()

if __name__ == '__main__':
    main()
