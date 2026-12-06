from pathlib import Path
from hashlib import file_digest
import json
import sys
import zipfile

import numpy as np
import pandas as pd

content = Path('/content')
data = content / 'nto-fourth-linear/assets/reference/2b/overnight/data'
prior = content / 'nto-fourth-linear/assets/prior'
current = content / 'pool-followup'
linear = content / 'nto-fourth-linear/result'
out = content / 'pool-followup-results'
out.mkdir(exist_ok=True)
sys.path.insert(0, str(data))
import score, submission


def read(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')
    assert frame.index.is_unique
    return frame


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


saved = {}
stats = {}
for part, suffix, raw in [('train', '-oof', 'held'), ('test', '', 'test')]:
    contest = read(data / (part + '.csv'))
    original = read(prior / f'yesno-routed-merged{suffix}.csv').loc[contest.index]
    incumbent = read(current / f'corpus-link-nested{suffix}.csv').loc[contest.index]
    proposed = read(linear / f'fourth-{raw}.csv').loc[contest.index]
    independent = proposed.ne(original).any(axis=1) & incumbent.eq(original).all(axis=1)
    assert (contest.loc[independent, 'answer_format'] == 'yesno').all()
    result = incumbent.copy()
    result.loc[independent] = proposed.loc[independent]
    path = out / f'pool-followup{suffix}.csv'
    result.to_csv(path)
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['post_id','date']).set_index('post_id')
    errors = submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),
                                       submission.read_csv(data / (part + '.csv'),['qid','answer_format']),set(posts.index))
    assert not errors
    assert all(str(posts.at[int(pid), 'date']) <= contest.at[qid, 'asked_at']
               for qid, row in result.iterrows() for pid in row.evidence.split())
    if part == 'test':
        assert result.index.equals(read(data / 'sample_submission.csv').index)
    stats[part] = dict(rows=len(result), switches=int(independent.sum()), sha256=digest(path))
    saved[part] = incumbent, result

incumbent, result = saved['train']
groups = read(data / 'train_groups.csv').group
gold = score.load_gold([str(data / 'train.csv')])
levels = {}
blocks = {}
for item in gold:
    qid = item['id']
    scores = [score.score_item(item, {'answer': t.at[qid,'answer'],
                                      'evidence':t.at[qid,'evidence'].split()})['s']
              for t in (incumbent, result)]
    vector = np.array([item['_w'], scores[0]*item['_w'], scores[1]*item['_w']])
    for key in ('all', item['level'], item['level']+'/'+item['answer_format']):
        levels.setdefault(key, np.zeros(3))[:] += vector
    blocks.setdefault(groups.at[qid], np.zeros(3))[:] += vector
stats['strata'] = {key: {'old':100*a/w,'new':100*b/w} for key,(w,a,b) in levels.items()}
rows = np.array(list(blocks.values()))
boot = rows[np.random.default_rng(42).integers(len(rows),size=(4000,len(rows)))].sum(1)
stats['paired_ci'] = (100*np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975])).tolist()
(out / 'merged-metrics.json').write_text(json.dumps(stats,indent=2))
print('NTO_MERGE',json.dumps({'all':stats['strata']['all'],'paired_ci':stats['paired_ci'],
                               'test':stats['test']}),flush=True)

with zipfile.ZipFile(content / 'pool-followup-result.zip','w',zipfile.ZIP_DEFLATED) as z:
    for path in out.iterdir():
        z.write(path,path.name)
