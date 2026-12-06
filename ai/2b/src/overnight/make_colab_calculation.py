"""Package a grouped pilot for generating numbers, dates and calculations."""
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import read

root = Path(__file__).resolve().parent
data = root / 'data'
train = read(data / 'train.csv')
groups = read(data / 'train_groups.csv').loc[train.index, 'group']
posts = pd.read_parquet(data / 'corpus.parquet').set_index('post_id')
names = ('calendar-reader', 'cloud-restricted4', 'cloud-restricted4-v1',
         'cloud-restricted4-v2', 'timeline', 'clauses')
readers = [read(root / f'{name}-oof.csv') for name in names]
planned = json.loads((root / 'checks/planned-search-lists.json').read_text())
linked = json.loads((root / 'linked-posts.json').read_text())
operations = json.loads((root / 'program-targets-train.json').read_text())
fit, held = next(GroupKFold(4).split(train, groups=groups))
assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
rng = random.Random(8576)


def terms(text):
    return {w[:5] for w in re.findall(r'[а-яa-z0-9]{3,}', text.lower().replace('ё', 'е'))}


def excerpt(text, question):
    query = terms(question)
    if len(text) <= 235:
        return text
    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    best = max(parts, key=lambda p: len(query & terms(p)) / (1 + len(p) / 300))
    return best[:235] if best == parts[0] else parts[0][:74] + ' / ' + best[:155]


def reference(row, fit):
    parsed = [list(map(int, t.at[row.Index, 'evidence'].split())) for t in readers]
    alternatives = linked.get(row.Index, [[], []])
    by_rank = [p for k in range(3) for part in parsed for p in part[k:k+1]]
    pool = list(dict.fromkeys([*parsed[0][:2], *alternatives[0][:2], *alternatives[1][:2],
                              *by_rank, *planned[row.Index]['rank'][:8]]))
    candidates = [p for p in pool if str(posts.at[p, 'date']) <= row.asked_at]
    if not fit:
        return candidates[:10], None

    gold_refs = [int(p) for p in row.evidence.split()
                 if str(posts.at[int(p), 'date']) <= row.asked_at]
    programs = operations.get(row.Index, [])
    formula = rng.choice(programs) if programs else None
    must_include = formula['posts'] if formula else gold_refs[:2]
    ids = list(dict.fromkeys([*must_include, *candidates]))[:10]
    rng.shuffle(ids)
    selected = [ids.index(p) + 1 for p in dict.fromkeys([*must_include, *gold_refs]) if p in ids]
    val = row.answer.replace(',', '.')
    if formula:
        args = [f'@{ids.index(p) + 1}' for p in formula['posts']] if formula.get('report_dates') else formula['args']
        val = f"{formula['op']}({','.join(args)})"
    return ids, val + '|' + ' '.join(map(str, selected[:5]))


def pack(index, training):
    result = []
    for row in train.iloc[index].itertuples():
        if row.answer_format not in ('number', 'date'):
            continue
        ids, label = reference(row, training)
        if not ids:
            continue
        papers = [{'id':p, 'date':str(posts.at[p, 'date']),
                   'text':excerpt(posts.at[p, 'text'], row.question)} for p in ids]
        item = {'qid':row.Index, 'question':row.question, 'date':row.asked_at,
                'format':row.answer_format, 'unit':row.unit, 'posts':papers}
        if training:
            item['target'] = label
            item['weight'] = .8 if row.level == 'light' else 1.15
        result.append(item)
    return result


training, validation = pack(fit, True), pack(held, False)
assert {r['qid'] for r in training}.isdisjoint(r['qid'] for r in validation)
assert all('target' not in r and 'weight' not in r for r in validation)
out = Path('/tmp/nto2b-colab-calculation.zip')
with ZipFile(out, 'w', ZIP_DEFLATED) as z:
    z.write(root / 'colab_calculation.py', 'calculate.py')
    z.write(data / 'submission.py', 'submission.py')
    z.writestr('fit.json', json.dumps(training, ensure_ascii=False))
    z.writestr('held.json', json.dumps(validation, ensure_ascii=False))
out.chmod(0o600)
readers[0].loc[[r['qid'] for r in validation]].to_csv(root / 'checks/colab-calc-base.csv')
with out.open('rb') as f:
    print(len(training),'fit',len(validation),'held',sum('(' in r['target'] for r in training),
          'verified calculation targets',hashlib.file_digest(f,'sha256').hexdigest())
