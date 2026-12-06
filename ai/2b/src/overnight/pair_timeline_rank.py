"""Learn to choose two dated reports whose topics and chronology agree."""
from collections import Counter
from itertools import product
import json
from math import log1p
import re

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

from compare import compare, read, score
from interval_pool import by_id, dates, duration, events, posts, proposals, questions, root, terms, train, test

groups = read(root / 'data/train_groups.csv').loc[train.index,'group']
gold = {r['id']:r for r in score.load_gold([str(root / 'data/train.csv')])}
vectors = np.load(root.parent / 'e5-vectors.npy', mmap_mode='r')
post_vectors = vectors[len(questions):]
linked = json.loads((root / 'linked-posts.json').read_text())
posterior = json.loads((root / 'duration-posterior.json').read_text())
search = json.loads((root / 'checks/endpoint-search.json').read_text())
sources = ('calendar-reader','cloud-restricted4','cloud-restricted4-v1',
           'cloud-restricted4-v2','event-pair-evidence','expanded-event-pairs','grounded-support')
readers = [pd.concat([read(root / f'{name}{suffix}.csv') for suffix in ('-oof','')])
           for name in sources]
base = readers[0]
day_index = dates.astype('int64')
months = ('январ','феврал','март','апрел','май','июн','июл','август','сентябр','октябр','ноябр','декабр')
month_idx = pd.DatetimeIndex(dates).month.to_numpy()
day_in_month = pd.DatetimeIndex(dates).day.to_numpy()
year_idx = pd.DatetimeIndex(dates).year.to_numpy()
verbs = tuple(re.compile(r) for r in (
    r'план|предлож|обеща|намерен|намеч',
    r'впервые|первое|старт|начал|запуст',
    r'закры|останов|перекры|прекращ',
    r'откры|заработ|возобнов|вернул',
    r'заверш|закончил|прош[её]л|состоял',
    r'отмен|передумал|перен[её]с|передвин',
))


def equal(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def topic_month(hint, ix):
    month = next((i+1 for i,m in enumerate(months) if m in hint),0)
    if not month:
        return 0.
    year = re.search(r'\b20\d\d\b',hint)
    if year and year_idx[ix] != int(year[0]):
        return -1.
    return float(month_idx[ix] == month)


def doc_features(qid, roles, i, q):
    guesses = [r.at[qid,'answer'] for r in readers]
    evidence = [r.at[qid,'evidence'].split() for r in readers]
    ranked = [sorted(d, key=d.get, reverse=True) for d in roles]
    upper = [list(map(str,ls)) for ls in linked[qid]]
    extra = [list(d) for d in search[qid]]
    choices = [list(dict.fromkeys([*ranked[k][:9],*upper[k][:6],*extra[k][:4]]))
               for k in range(2)]
    ids = list(dict.fromkeys([*choices[0],*choices[1]]))
    idx = dict(zip(ids,by_id.get_indexer(list(map(int,ids)))))
    assert min(idx.values()) >= 0
    asked = np.datetime64(q.asked_at,'D')
    assert (dates[list(idx.values())] <= asked).all()
    strings = {p:posts.text.iat[ix].lower() for p,ix in idx.items()}
    titles = {p:re.split(r'\n|(?<=[.!?])\s',s,maxsplit=1)[0][:170] for p,s in strings.items()}
    tokens = {p:set(terms(s)) for p,s in strings.items()}
    title_terms = {p:set(terms(s)) for p,s in titles.items()}
    df = Counter(t for w in tokens.values() for t in w)
    idf = {t:log1p((len(ids)+1)/(n+1)) for t,n in df.items()}
    when = {p:int(day_index[ix]) for p,ix in idx.items()}
    # Keep route numbers, years and names visible as separate features.
    numerals = {p:set(re.findall(r'(?<!\d)\d{1,5}(?!\d)',s)) for p,s in strings.items()}
    query = set(terms(q.question))
    sides = [h.lower() for h in events(q.question)]
    term_sides = [set(terms(s)) for s in sides]
    cue_sides = [[bool(p.search(h)) for p in verbs] for h in sides]
    opposite = lambda k: 1-k
    embedding = {p:post_vectors[ix] for p,ix in idx.items()}
    rows = []
    for k in range(2):
        hi, other = ranked[k],ranked[opposite(k)]
        side, alt = term_sides[k],term_sides[opposite(k)]
        feats = {}
        for p in choices[k]:
            ix = idx[p]
            head = title_terms[p]
            body = tokens[p]
            cue = [bool(v.search(strings[p])) for v in verbs]
            role = roles[k].get(p,-15.)
            anti = roles[opposite(k)].get(p,-15.)
            lexical = sum(idf[t] for t in side & body)/(1+len(side))
            contrast = lexical - sum(idf[t] for t in alt & body)/(1+len(alt))
            neighbourhood = [s for s in choices[k] if s != p and abs(when[s]-when[p])<=4]
            peers = [s for s in choices[k][:10] if s != p and float(embedding[p]@embedding[s])>.86]
            same_earlier = sum(when[s]<when[p] for s in peers)
            same_later = sum(when[s]>when[p] for s in peers)
            feats[p]=[role,role-anti,hi.index(p) if p in hi else 55,
                      other.index(p) if p in other else 55,
                      upper[k].index(p) if p in upper[k] else 35,
                      extra[k].index(p) if p in extra[k] else 40,
                      lexical,contrast,len(head&side)/(1+len(side)),len(head&query)/(1+len(query)),
                      float(embedding[p]@vectors[i]),log1p((asked-dates[ix]).astype('int64')),
                      topic_month(sides[k],ix),len(neighbourhood),same_earlier,same_later,
                      sum(wanted and got for wanted,got in zip(cue_sides[k],cue)),
                      sum(p in ev[:3] for ev in evidence),p in evidence[0][:2],
                      bool(re.search(r'перв|впервые',sides[k])),bool(re.search(r'последн|окончатель',sides[k]))]
        rows.append(feats)
    return choices,rows,idx,when,tokens,title_terms,numerals,embedding,idf,guesses,evidence


def prepare(qid, roles, train_fit):
    i = questions.index.get_loc(qid)
    q=questions.loc[qid]
    values=doc_features(qid,roles,i,q)
    choices, rows, idx, when, words, titles, nums, emb, idf, guesses, evidence = values
    primary = guesses[0]
    refs = evidence[0]
    history = posterior[qid]
    baseline_feats = [0.] * (2 * len(next(iter(rows[0].values()))) + 8)
    features, target, records = [], [], []

    def add(a,proof,field,base_row=False):
        ballots = [equal(a,v) for v in guesses]
        p = max((x[0] for v,x in history.items() if equal(a,v)),default=0.)
        pre = max((x[0] for v,x in proposals[qid].items() if equal(a,v)),default=-15.)
        n = score.norm(a,'number')[0]
        magnitude = log1p(abs(n)) if isinstance(n,float) else -1.
        features.append([base_row,*ballots,sum(ballots),p,pre,magnitude,'месяц' in q.unit,*field])
        records.append((a,' '.join(proof)))
        if train_fit:
            target.append(score.score_item(gold[qid],{'answer':a,'evidence':proof})['s']+.35)

    add(primary,refs,baseline_feats,base_row=True)
    seen = set()
    for a,b in product(*choices):
        if when[b] <= when[a]:
            continue
        start, end = [pd.Timestamp(dates[idx[p]]) for p in (a,b)]
        val = str(duration(start,end,q.unit))
        pair = (' '.join([a,b]),val)
        if pair in seen:
            continue
        seen.add(pair)
        lexical = sum(idf[t] for t in words[a]&words[b]) / (1 + min(len(words[a]),len(words[b])))
        head_overlap = len(titles[a]&titles[b])/(1+min(len(titles[a]),len(titles[b])))
        feats=[*rows[0][a],*rows[1][b],lexical,head_overlap,float(emb[a]@emb[b]),
               len(nums[a]&nums[b]),abs(day_in_month[idx[a]]-day_in_month[idx[b]]),
               log1p(when[b]-when[a]),a in refs and b in refs,
               log1p(int(np.datetime64(q.asked_at,'D').astype('int64')-when[b]))]
        supporting = list(dict.fromkeys([a,b,*refs]))[:5]
        add(val,supporting,feats)
    return np.array(features,dtype='float32'),np.array(target),records


def load_roles(fold):
    path = root / f'checks/event-token-roles-nested-{fold}.jsonl'
    return {r['qid']:r['scores'] for r in map(json.loads,path.read_text().splitlines())}


def run():
    out = base.copy()
    splits = [*GroupKFold(4).split(train,groups=groups),
              (np.arange(len(train)),np.arange(len(train),len(questions)))]
    for fold,(fit,held) in enumerate(splits):
        roles = load_roles(fold)
        chosen = [q for q in questions.index[fit] if q in roles]
        material = [prepare(q,roles[q],True) for q in chosen]
        sizes = [len(entry[0]) for entry in material]
        weight = np.repeat([np.sqrt(gold[q]['_w']) for q in chosen],sizes)
        dataset = Pool(np.vstack([r[0] for r in material]),
                       np.concatenate([r[1] for r in material]),
                       group_id=np.repeat(np.arange(len(sizes)),sizes),group_weight=weight)
        model = CatBoostRanker(loss_function='PairLogit:max_pairs=320',iterations=240,depth=4,
                               learning_rate=.055,l2_leaf_reg=12,random_seed=42,thread_count=2,
                               verbose=False,allow_writing_files=False)
        model.fit(dataset)
        for qid in questions.index[held]:
            if qid not in roles:
                continue
            x,_,opts = prepare(qid,roles[qid],False)
            rank = model.predict(x)
            selected = int(rank.argmax())
            if rank[selected]-rank[0] > .25:
                out.loc[qid] = opts[selected]
        print('fold',fold, 'training pairs',sum(sizes),flush=True)
    for part,suffix in [(train,'-oof'),(test,'')]:
        r = out.loc[part.index]
        r.to_csv(root / f'pair-timeline-rank{suffix}.csv')
        print(r.answer.ne(base.loc[part.index,'answer']).sum(),'answer changes',suffix or 'test')
    compare(root / 'calendar-reader-oof.csv',root / 'pair-timeline-rank-oof.csv')


if __name__ == '__main__':
    run()
