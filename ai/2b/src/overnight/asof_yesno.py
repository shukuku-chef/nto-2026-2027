"""Use the date in a yes/no question to rank answers and their evidence."""
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score
from quantities import dates as date_mentions, months

root = Path(__file__).resolve().parent
data = root / 'data'
train, test = [read(data / f'{part}.csv') for part in ('train', 'test')]
questions = pd.concat([train, test])
groups = read(data / 'train_groups.csv').loc[train.index, 'group']
gold = {r['id']: r for r in score.load_gold([str(data / 'train.csv')])}
posts = pd.read_parquet(data / 'corpus.parquet').set_index('post_id')
vectors = np.load(root.parent / 'e5-vectors.npy', mmap_mode='r')
retrieval = np.load(root.parent / 'retrieval-candidates.npz')['idx']
planned = json.loads((root / 'checks/planned-search-lists.json').read_text())

names = ('token-pair-reranked', 'cloud-restricted4', 'cloud-restricted4-v1',
         'cloud-restricted4-v2', 'complete-answer-evidence', 'program', 'proof-reader')
readers = [pd.concat([read(root / f'{name}{suffix}.csv') for suffix in ('-oof', '')]).loc[questions.index]
           for name in names]
likelihood = json.loads((root / 'complete-answer-scores.json').read_text())
labels = ('yes', 'no', 'promised', 'no_info')
cues = [re.compile(p) for p in (
    r'\b(?:уже|действу\w+|возобнов\w+|начал\w+|откры\w+|заработ\w+|состоял\w+|разреш\w+|продолжа\w+|работает|ходят)\b',
    r'\b(?:нет|пока не|ещ[её] не|не будет|прекрат\w+|закры\w+|запрет\w+|отмен\w+|приостанов\w+|невозмож\w+)\b',
    r'\b(?:состоится|планиру\w+|ожида\w+|намеч\w+|появится|откро\w+|начн\w+|запланир\w+)\b',
    r'\b(?:подтверд\w+|объяв\w+|сообщ\w+|уточн\w+|впервые|наконец)\b',
)]
month_pattern = re.compile(r'\b('+'|'.join(rf'{m}\w*' for m in months if m!='ма')+
                           r'|ма[йяе])(?:\s+(20\d\d))?\b')


def terms(text):
    return {t[:5] for t in re.findall(r'[а-яa-z0-9]{3,}', text.lower().replace('ё', 'е'))}


def target_date(text, asked):
    for day, _, kind in date_mentions(text, asked):
        if kind in (1, 2, 3) and day <= asked:
            return day, True
    phrase = month_pattern.search(text)
    if phrase:
        month = next(j+1 for j, prefix in enumerate(months) if phrase[1].startswith(prefix))
        year = int(phrase[2] or asked.year)
        if phrase[2] is None and month > asked.month:
            year -= 1
        prefix = text[max(0, phrase.start()-24):phrase.start()]
        day = 5 if 'начал' in prefix else 24 if 'конц' in prefix else 15
        when = date(year, month, day)
        if when <= asked:
            return when, True
    return asked, False


def build(i, r):
    qid = r.Index
    asked = date.fromisoformat(r.asked_at)
    target, explicit = target_date(r.question.lower(), asked)
    guesses = [t.answer.iat[i] for t in readers]
    ev = [t.evidence.iat[i].split() for t in readers]
    ids = list(dict.fromkeys([*(int(p) for s in ev for p in s[:4]),
                              *planned[qid]['rank'][:12],
                              *(int(posts.index[j]) for j in retrieval[i, :24] if j >= 0)]))
    docs = posts.loc[ids]
    docs = docs[docs.date.astype(str) <= r.asked_at]
    semantic = vectors[len(questions)+posts.index.get_indexer(docs.index)] @ vectors[i]
    words = terms(r.question)
    info = []
    for sim, (pid, post) in zip(semantic, docs.iterrows()):
        published = date.fromisoformat(str(post.date))
        lines = re.split(r'(?<=[.!?])\s+|\n+', post.text.lower())
        strength = [len(words & terms(line)) / max(1, len(words)) for line in lines]
        selected = sorted(zip(strength, lines), reverse=True)[:3]
        overlap, snippet = selected[0]
        kinds = [max((v for v, line in selected if c.search(line)), default=0.) for c in cues]
        dates = [d for d,_,style in date_mentions(snippet, published) if style in (1,2,3) and d <= asked]
        nearest = min(dates, key=lambda x: abs((x-target).days), default=published)
        gap = (nearest-target).days
        vote = sum(1/(1+s.index(str(pid))) for s in ev if str(pid) in s)
        quality = .65*float(sim) + .25*overlap + .025*vote
        closeness = np.exp(-abs(gap)/40)
        info.append((quality, str(pid), gap, closeness, vote, *kinds))
    likelihood_row = likelihood[qid]
    logits = dict(zip(likelihood_row['options'], likelihood_row['logits']))
    base = guesses[0]
    base_ev = ev[0]
    conf = max(logits.values(), default=-25.)
    x, y, options = [], [], []
    for k, label in enumerate(labels):
        ranked = sorted(info, key=lambda f: f[0]+.10*f[3]+.28*f[5+min(k,3)], reverse=True)
        if label == base or label == 'no_info':
            evidence = base_ev if label != 'no_info' else []
        else:
            evidence = list(dict.fromkeys([*(f[1] for f in ranked[:2]), *base_ev]))[:5]
        traits = [0.]*18
        for j, (value, _, gap, close, vote, *kinds) in enumerate(ranked[:2]):
            traits[j*9:(j+1)*9] = [value, np.sign(gap)*np.log1p(abs(gap)), close, vote, *kinds,
                                    kinds[min(k,3)]*close]
        flags = [float(p in r.question.lower()) for p in ('план', 'уже', 'ещё', 'сейчас', 'снова', 'можно', 'был')]
        matching = [guess == label for guess in guesses]
        x.append([*(j==k for j in range(len(labels))), *matching, sum(matching),
                  logits.get(label,-25)-conf, explicit, r.level=='light', *flags, *traits])
        options.append((label, ' '.join(evidence)))
        if qid in gold:
            y.append(score.score_item(gold[qid],{'answer':label,'evidence':evidence})['s'])
    return np.array(x), np.array(y), options


rows = {i:build(i, r) for i,r in enumerate(questions.itertuples()) if r.answer_format == 'yesno'}
folds = [*GroupKFold(4).split(train,groups=groups),
         (np.arange(len(train)),np.arange(len(train),len(questions)))]
base = readers[0]
out = base.copy()
for fit, held in folds:
    selected = [rows[i] for i in fit if i in rows]
    x = np.vstack([v[0] for v in selected])
    y = np.concatenate([v[1] for v in selected])
    weight = np.repeat([np.sqrt(gold[questions.index[i]]['_w']) for i in fit if i in rows], len(labels))
    scaler = StandardScaler().fit(x)
    reg = Ridge(alpha=65).fit(scaler.transform(x),y,sample_weight=weight)
    for i in held:
        if i not in rows:
            continue
        x, _, options = rows[i]
        guessed = base.answer.iat[i]
        expected = reg.predict(scaler.transform(x))
        winner = int(expected.argmax())
        if guessed in labels and expected[winner]-expected[labels.index(guessed)] > .12:
            out.iloc[i] = options[winner]
for part,suffix in [(train,'-oof'),(test,'')]:
    result = out.loc[part.index]
    result.to_csv(root/f'asof-yesno{suffix}.csv')
    print(len(result[result.answer.ne(base.loc[part.index,'answer'])]),'answers changed',suffix or 'test')
compare(root/'token-pair-reranked-oof.csv', root/'asof-yesno-oof.csv')
