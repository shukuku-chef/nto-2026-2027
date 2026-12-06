"""Find shortlists of reports for the two endpoints of a duration."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from compare import read, score
from compact_pointer import events

root = Path(__file__).resolve().parent
train, test = [read(root / 'data' / f'{part}.csv') for part in ('train', 'test')]
questions = pd.concat([train, test])
posts = pd.read_parquet(root / 'data/corpus.parquet')
by_id = pd.Index(posts.post_id)
dates = pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]')
prior = np.load(root.parent / 'retrieval-candidates.npz')['idx']
proposals = json.loads((root / 'interval-proposals.json').read_text())
baseline = pd.concat([read(root / f'three-reads-final{s}.csv') for s in ('-oof', '')])

def terms(s):
    return [w[:6] for w in re.findall(r'[а-яa-z0-9]{2,}', s.lower().replace('ё','е'))]

def duration(d1,d2,unit):
    if unit == 'дней':
        return (d2-d1).days
    months = (d2.year-d1.year)*12 + d2.month-d1.month - (d2.day<d1.day)
    return months if 'месяц' in unit else months//12

def main():
    vectorizer = TfidfVectorizer(analyzer=terms, min_df=2, sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(posts.text.fillna(''))
    pools = {}
    stats = []
    for qid, choices in proposals.items():
        row = questions.loc[qid]
        pos = questions.index.get_loc(qid)
        visible = np.flatnonzero(dates <= np.datetime64(row.asked_at))
        hints = events(row.question)
        # Keep some reports from each retrieval method, even when the others miss a name.
        sim = (matrix @ vectorizer.transform([*hints, row.question]).T).toarray()
        prior_rows = [p for p in prior[pos] if p >= 0 and dates[p] <= np.datetime64(row.asked_at)]
        aggregate = [int(p) for p in baseline.at[qid, 'evidence'].split()]
        for b in list(choices.values())[:5]:
            aggregate.extend(b[1:])
        for end in (0,1):
            weights = .65*sim[visible,end] + .35*sim[visible,2]
            best = visible[np.argsort(-weights,kind='stable')[:6]]
            aggregate.extend(map(int, posts.post_id.iloc[best]))
        aggregate.extend(map(int, posts.post_id.iloc[prior_rows]))
        ids = list(dict.fromkeys(aggregate))[:52]
        assert all(dates[p] <= np.datetime64(row.asked_at) for p in by_id.get_indexer(ids))
        pools[qid] = dict(events=hints, ids=ids)
        if qid in train.index:
            gold = [int(p) for p in row.evidence.split()]
            ds = sorted(set(posts.date.iloc[by_id.get_indexer([p for p in ids if p in gold])]))
            truth = score.norm(row.answer,'number')[0]
            dates_held = [pd.Timestamp(d) for d in ds]
            has_pair = any(score.correct(float(duration(a,b,row.unit)),truth,'number') for a in dates_held for b in dates_held if b > a)
            stats.append([bool(set(gold)&set(ids)), set(gold)<=set(ids), has_pair])
    (root/'interval-post-pool.json').write_text(json.dumps(pools, ensure_ascii=False))
    print('Train duration questions:',len(stats),'any/all gold, official interval from dated gold:',np.sum(stats,axis=0))

if __name__ == '__main__':
    main()
