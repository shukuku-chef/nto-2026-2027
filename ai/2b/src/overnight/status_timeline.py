"""Look for updates on planned events before the question date."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import read

root = Path(__file__).resolve().parent
train, test = [read(root / 'data' / f'{part}.csv') for part in ('train', 'test')]
questions = pd.concat([train, test])
groups = read(root / 'data/train_groups.csv').loc[train.index, 'group']
posts = pd.read_parquet(root / 'data/corpus.parquet').set_index('post_id')
prior = np.load(root.parent / 'retrieval-candidates.npz')['idx']
vectors = np.load(root.parent / 'e5-vectors.npy', mmap_mode='r')

def both(stem):
    return pd.concat([read(root / f'{stem}{suffix}.csv') for suffix in ('-oof', '')]).loc[questions.index]

baseline = both('three-source-metric')
readers = [both(name) for name in ('cloud-restricted4', 'cloud-restricted4-v1', 'cloud-restricted4-v2',
                                   'grounded', 'witness', 'timeline', 'clauses')]
cues = {
    'cancelled': r'отмен(?:или|[её]н[аоы]?|яется)|не состоится|проводиться не будет|отказались от проведения',
    'postponed': r'перен[её]с(?:ли|ён[аоы]?|ен[аоы]?)|перенос(?:ится|ят)|отлож(?:или|ен[аоы]?)|нов(?:ая|ую) дат',
    'done': r'состоял(?:ся|ась|ось)|прош(?:[её]л|л[аио])|откры(?:ли|лся|лась|то)|заверш(?:или|[её]н[аоы]?|ился|илась)|запустили',
    'promised': r'состоится|пройд[её]т|планиру(?:ют|ется)|запланирован|откро(?:ют|ется)|назнач(?:или|ен[аоы]?)',
}
patterns = {label: re.compile(exp) for label, exp in cues.items()}
classes = [*patterns, 'no_info']

def words(s):
    return {t[:5] for t in re.findall(r'[а-яa-z0-9]{3,}', s.lower().replace('ё','е'))}

def features(i):
    row = questions.iloc[i]
    pos = questions.index[i]
    base = baseline.loc[pos]
    all_ids = [str(posts.index[j]) for j in prior[i] if j >= 0]
    rankings = [base.evidence.split(), *[r.at[pos, 'evidence'].split() for r in readers]]
    pool = list(dict.fromkeys([p for ids in rankings for p in ids[:3]] + all_ids[:30]))
    docs = posts.loc[[int(pid) for pid in pool]]
    docs = docs[docs.date.astype(str) <= row.asked_at]
    positions = posts.index.get_indexer(docs.index)
    sem = vectors[len(questions) + positions] @ vectors[i]
    wq = words(re.sub(r'^.*?(?:статус|прош[её]л ли|состоится ли)', '', row.question.lower()))
    votes = {label: [r.at[pos, 'answer'] == label for r in readers] for label in classes}
    recent = {label: [] for label in cues}
    for sem_score, (pid, post) in zip(sem, docs.iterrows()):
        pid = str(pid)
        age = (pd.Timestamp(row.asked_at) - pd.Timestamp(post.date)).days
        hits = sum(pid in ids[:3] for ids in rankings)
        sentences = re.split(r'[.!?\n]+', post.text.lower())
        for label, pattern in patterns.items():
            term_overlap = [len(wq & words(s)) / max(1, len(wq)) for s in sentences if pattern.search(s)]
            if term_overlap:
                support = .35 * float(sem_score) + .4 * max(term_overlap) + .15 * min(hits, 4) / 4 + .1 * np.exp(-age / 100)
                recent[label].append((support, age, hits, pid))
    vec = []
    for label in classes:
        ranked = sorted(recent.get(label, []), reverse=True)
        s, age, count, _ = ranked[0] if ranked else (0, 1000, 0, '')
        vec.extend([base.answer == label, *votes[label], s, np.log1p(age), count, min(5, len(ranked))])
    return vec, recent

x = {i: features(i) for i in np.flatnonzero(questions.answer_format.eq('status'))}
out = baseline.copy()
folds = [*GroupKFold(4).split(train, groups=groups),
         (np.arange(len(train)), np.arange(len(train), len(questions)))]
for fit, held in folds:
    ids = [i for i in fit if i in x]
    matrix = np.array([x[i][0] for i in ids])
    scaler = StandardScaler().fit(matrix)
    clf = LogisticRegression(C=.045, max_iter=500, class_weight='balanced', random_state=42)
    clf.fit(scaler.transform(matrix), train.answer.iloc[ids])
    for i in held:
        if i not in x:
            continue
        feats, evidence = x[i]
        p = dict(zip(clf.classes_, clf.predict_proba(scaler.transform([feats]))[0]))
        label = max(p, key=p.get)
        pos = questions.index[i]
        old = baseline.at[pos, 'answer']
        if label == old or p[label] < .45 or p[label] - p.get(old, 0) < .20 or not evidence.get(label):
            continue
        _, _, _, pid = max(evidence[label])
        ids = list(dict.fromkeys([pid, *out.at[pos, 'evidence'].split()]))[:5]
        out.loc[pos, ['answer', 'evidence']] = [label, ' '.join(ids)]
for part, suffix in [(train, '-oof'), (test, '')]:
    out.loc[part.index].to_csv(root / f'status-timeline{suffix}.csv')
