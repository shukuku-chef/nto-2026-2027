"""Rank intervals from publication dates and dates mentioned in the posts."""
from collections import defaultdict
from datetime import date
import json
from itertools import product
from pathlib import Path
import re

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

from compare import read, score
from interval_pool import duration, events, terms
from quantities import dates as date_mentions

root = Path(__file__).resolve().parent
train, test = [read(root / 'data' / f'{part}.csv') for part in ('train', 'test')]
questions = pd.concat([train, test])
groups = read(root / 'data/train_groups.csv').loc[train.index, 'group']
gold = {g['id']: g for g in score.load_gold([str(root / 'data/train.csv')])}
locations = {r['qid']: r['scores'] for r in map(json.loads, (root / 'checks/event-locations.jsonl').read_text().splitlines())}
prior = [json.loads((root / f'{name}.json').read_text()) for name in
         ('interval-proposals', 'linked-intervals', 'duration-posterior')]
likelihood = json.loads((root / 'complete-answer-scores.json').read_text())
posts = pd.read_parquet(root / 'data/corpus.parquet').set_index('post_id')
vectors = np.load(root.parent / 'e5-vectors.npy', mmap_mode='r')

def both(stem):
    return pd.concat([read(root / f'{stem}{suffix}.csv') for suffix in ('-oof', '')]).loc[questions.index]

base = both('event-and-evidence')
readers = [both(name) for name in ('three-source-metric', 'cloud-restricted4',
                                  'cloud-restricted4-v1', 'cloud-restricted4-v2', 'grounded', 'witness')]
explicit_iso = re.compile(r'\b20\d\d-[01]\d-[0-3]\d\b')

def normalize_terms(text):
    return set(terms(text))

def mentions(text, published):
    yield from date_mentions(text.lower(), published)
    for m in explicit_iso.finditer(text):
        try:
            yield date.fromisoformat(m[0]), m.start(), 6
        except ValueError:
            pass

def support(post, begin, cur_event, other_event, published, asked, conf, other, rank):
    text = post.text
    words = normalize_terms(text)
    seen = set()
    for day, offset, kind in mentions(text, published):
        if day > asked or day.year < 2019 or (day, kind) in seen:
            continue
        seen.add((day, kind))
        snippet = normalize_terms(text[max(0, offset-100):offset+110]) if kind else words
        rel = len(cur_event & snippet) / max(1, len(cur_event))
        contrast = rel - len(other_event & snippet) / max(1, len(other_event))
        prev = (published - day).days
        feature = [conf, conf-other, rank, rel, contrast, kind == 0, kind in (1, 2, 6), kind == 3,
                   kind in (4, 5), np.sign(prev)*np.log1p(abs(prev)), np.log1p((asked-day).days),
                   offset/max(1, len(text)), begin]
        strength = conf - .09*rank + 5.0*rel + 2.0*contrast + (1.0 if kind == 0 else -.3)
        yield day, feature, strength

def matches(val, y):
    if y is None:
        return False
    return score.correct(score.norm(val, 'number')[0], score.norm(y, 'number')[0], 'number')

def make(qid):
    row = questions.loc[qid]
    asked = date.fromisoformat(row.asked_at)
    clauses = list(map(normalize_terms, events(row.question)))
    whole = normalize_terms(row.question)
    leading = list(map(int, base.at[qid, 'evidence'].split()))
    sides = [{int(p): s for p, s in table.items()} for table in locations[qid]]
    by_side = []
    for side in range(2):
        primary, alternate = sides[side], sides[1-side]
        ids = sorted(primary, key=primary.get, reverse=True)[:11]
        shortlist = list(dict.fromkeys([*ids, *(p for p in leading[:3] if p in primary)]))
        options = []
        for rank, pid in enumerate(shortlist):
            post = posts.loc[pid]
            published = date.fromisoformat(str(post.date))
            assert published <= asked
            for day, f, strength in support(post, side == 0, clauses[side], clauses[1-side],
                                            published, asked, primary[pid], alternate[pid], rank):
                options.append((day, pid, f, strength))
        options.append((asked, 0, [-6,0,20,0,0,0,0,0,0,0,0,0,side==0], -6.0))
        for day, offset, kind in mentions(row.question, asked):
            if kind == 0 or day > asked or day.year < 2019:
                continue
            context = normalize_terms(row.question[max(0,offset-100):offset+100])
            rel = len(clauses[side]&context)/max(len(clauses[side]),1)
            options.append((day, 0, [-2,0,18,rel,0,0,1,0,0,0,np.log1p((asked-day).days),0,side==0], -2+rel))
        by_side.append(sorted(options, key=lambda x:x[3], reverse=True)[:45])

    values = defaultdict(list)
    position = {p: posts.index.get_loc(p) for p in set(sides[0])}
    for a,b in product(*by_side):
        first,left,fa,sa = a
        second,right,fb,sb = b
        if second < first or (left == 0 and right == 0):
            continue
        gap = int(duration(first,second,row.unit))
        sim = float(vectors[len(questions)+position[left]]@vectors[len(questions)+position[right]]) if left and right else 0
        ids = list(dict.fromkeys(p for p in (left,right) if p))
        features = [*fa,*fb,sim,int(left == right),sum(p in leading for p in ids),len(ids),
                    np.log1p(gap),abs(sa-sb),sa+sb,int(first == asked or second == asked)]
        strength = sa+sb+2*sim
        values[str(gap)].append((strength, features, ids))
    baseline = base.at[qid, 'answer']
    base_ev = base.at[qid, 'evidence'].split()
    contexts = likelihood[qid]
    ll = dict(zip(contexts['options'],contexts['logits']))
    guesses = [r.at[qid,'answer'] for r in readers]
    candidate_vals = list(dict.fromkeys([baseline,*guesses, *values]))
    xs, ys, selected = [], [], []
    for val in candidate_vals:
        contenders = sorted(values[val], key=lambda entry:entry[0], reverse=True)
        proofs = contenders[:2] if val != baseline and contenders else [(0,[0]*34,[])]
        for strength, pair, ids in proofs:
            # The first choice is the existing answer and its existing evidence.
            supporting = list(dict.fromkeys([*map(str,ids),*base_ev]))[:5]
            votes = [matches(val, guess) for guess in guesses]
            lp = max((lp for opt,lp in ll.items() if matches(opt,val)),default=-25.)
            rank = [next((1/(j+1) for j,k in enumerate(t.get(qid,{})) if matches(k,val)),0.) for t in prior]
            x = [val == baseline, row.unit=='дней', len(whole), *votes, sum(votes), lp, *rank,
                 len(contenders), strength, *pair]
            xs.append(x)
            selected.append((val, ' '.join(supporting)))
            if qid in gold:
                target = score.score_item(gold[qid],{'answer':val,'evidence':supporting})['s']
                ys.append(target + .35)
    return np.array(xs,dtype=np.float32), np.array(ys), selected

cache = {q:make(q) for q in locations}
out = base.copy()
print('Questions', len(cache), 'candidates', sum(len(x[0]) for x in cache.values()), flush=True)
splits = [*GroupKFold(4).split(train,groups=groups),
          (np.arange(len(train)),np.arange(len(train),len(questions)))]
for fit, held in splits:
    ids = [qid for qid in train.index[fit] if qid in cache]
    X = np.vstack([cache[q][0] for q in ids])
    y = np.concatenate([cache[q][1] for q in ids])
    sizes = [len(cache[q][2]) for q in ids]
    weights = np.repeat([np.sqrt(gold[q]['_w']) for q in ids],sizes)
    model = CatBoostRanker(loss_function='PairLogit:max_pairs=300',iterations=240,depth=4,
                           learning_rate=.055,l2_leaf_reg=8,random_seed=42,thread_count=2,
                           verbose=False,allow_writing_files=False)
    model.fit(Pool(X,label=y,group_id=np.repeat(np.arange(len(ids)),sizes),group_weight=weights))
    for qid in questions.index[held]:
        if qid not in cache:
            continue
        x, _, opts = cache[qid]
        best = int(model.predict(x).argmax())
        out.loc[qid, ['answer','evidence']] = opts[best]
for table,suffix in [(train,'-oof'),(test,'')]:
    out.loc[table.index].to_csv(root / f'date-span-rank{suffix}.csv')
