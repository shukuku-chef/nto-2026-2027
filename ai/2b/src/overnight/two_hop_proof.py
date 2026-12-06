"""Evaluate adding one newly retrieved publication while preserving the answer."""
from datetime import date
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
import submission
from focus_grounding import proof_score, stems
from split_by_ids import reader_folds


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def read_json(path):
    return json.loads(path.read_text())


def prefixes(old, candidates, probabilities, margin):
    if not len(candidates) or np.isinf(margin):
        return old
    n = len(old)
    best = n + int(np.argmax(probabilities[n:]))
    p = probabilities[best] - margin
    if p < .30:
        return old
    rank = next((i for i in range(n) if p > probabilities[i]), n)
    return (old[:rank] + [candidates[best - n]] + old[rank:])[:5]


def run():
    train, test = (read(data / f'{part}.csv') for part in ('train', 'test'))
    questions = pd.concat([train, test])
    base = pd.concat([read(root / f'numeric-archive{suffix}.csv') for suffix in ('-oof', '')]).loc[questions.index]
    new = read_json(next(inputs.rglob('two-hop-source-lists.json')))
    existing = [read_json(root / 'checks' / f'{name}-search-lists.json') for name in ('planned', 'passage')]
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['post_id', 'date', 'text', 'channel_type']).set_index('post_id')
    vectors = np.load(next(inputs.rglob('portable-evaluation.json')).parent / 'reference/2b/e5-vectors.npy', mmap_mode='r')
    kinds = ('number', 'date', 'yesno', 'status', 'choice')
    cases = []
    for i, q in enumerate(questions.itertuples()):
        qid = q.Index
        answer = base.at[qid, 'answer']
        old = list(map(int, base.at[qid, 'evidence'].split()))
        extra = [p for p in new[qid]['rank'] if p not in old] if answer not in score.SPECIAL else []
        earlier = list(dict.fromkeys(p for table in existing for p in table[qid]['rank'][:12] if p not in {*old, *extra}))
        refs = old + extra + earlier
        ix = posts.index.get_indexer(refs)
        assert np.all(ix >= 0)
        vs = vectors[len(questions) + ix]
        sim = vs @ vectors[i]
        shared = vs @ vs[:len(old)].T
        target = set(gold[qid]['_G']) if qid in gold else set()
        tokens = stems(q.question)
        asked = date.fromisoformat(q.asked_at)
        packet = dict(question=q.question, unit=q.unit, format=q.answer_format, date=q.asked_at)
        rows = []
        for rank, (post_id, article) in enumerate(zip(refs, posts.iloc[ix].itertuples())):
            age = (asked - date.fromisoformat(str(article.date))).days
            assert age >= 0
            text = article.text
            phrase = max(re.split(r'(?<=[.!?])\s+|\n+', text), key=lambda s: len(stems(s) & tokens) / (1 + len(s) / 250))
            same_answer = 0.
            if answer not in score.SPECIAL and q.answer_format in ('date', 'number'):
                same_answer = proof_score(answer, packet, [{'text': text, 'date': str(article.date)}])
            similarity = np.delete(shared[rank], rank) if rank < len(old) else shared[rank]
            rows.append([sim[rank], len(stems(text) & tokens), len(stems(phrase) & tokens), len(stems(text[:175]) & tokens),
                         np.log1p(age), np.log1p(len(text)), same_answer, similarity.max(initial=0),
                         article.channel_type == 'СМИ', article.channel_type == 'Афиша', *[q.answer_format == kind for kind in kinds],
                         rank < len(old), 1 / (1 + rank) if rank < len(old) else 0.,
                         *[1 / (1 + bank.index(post_id)) if post_id in bank else 0. for bank in (table[qid]['rank'] for table in existing)]])
        cases.append((np.asarray(rows, dtype='float32'), np.isin(refs, sorted(target)), old, extra))
    print('Prepared', len(cases), 'questions', flush=True)

    groups = read(data / 'train_groups.csv').loc[train.index, 'group']
    folds = reader_folds(train, groups, source / 'kaggle/four-output')
    weights = np.array([gold[qid]['_w'] for qid in train.index])
    margins = (float('inf'), .06, .16, .25, .34)
    cached = {}

    def fit_model(positions):
        selected = [i for i in positions if len(cases[i][0])]
        xx = np.vstack([cases[i][0] for i in selected])
        yy = np.concatenate([cases[i][1] for i in selected])
        ww = np.concatenate([np.full(len(cases[i][0]), np.sqrt(weights[i] / len(cases[i][0]))) for i in selected])
        return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=12, min_samples_leaf=55,
                 l2_regularization=7, random_state=42).fit(xx, yy, sample_weight=ww / ww.mean())

    def predict(model, positions):
        result = []
        for i in positions:
            features, _, old, extra = cases[i]
            if not extra:
                result.append([old] * len(margins))
                continue
            probs = model.predict_proba(features[:len(old) + len(extra)])[:, 1]
            result.append([prefixes(old, extra, probs, margin) for margin in margins])
        return result

    def values(i, options):
        item = gold[questions.index[i]]
        answer = base.iloc[i].answer
        return [score.score_item(item, dict(answer=answer, evidence=ev))['s'] for ev in options]

    result = base.copy()
    diagnostics = np.zeros((len(train), len(margins)))
    test_oof = []
    for j, (fit, held) in enumerate(folds):
        deltas = np.zeros(len(margins))
        for k, (_, inner) in enumerate(folds):
            if j == k:
                continue
            key = tuple(sorted((j, k)))
            if key not in cached:
                cached[key] = fit_model(np.setdiff1d(fit, inner))
            for i, opts in zip(inner, predict(cached[key], inner)):
                v = np.asarray(values(i, opts))
                deltas += weights[i] * (v - v[0])
        m = int(np.argmax(deltas - np.r_[0., np.full(len(margins) - 1, .003 * weights[fit].sum())]))
        for i, opts in zip(held, predict(fit_model(fit), held)):
            diagnostics[i] = values(i, opts)
            result.iat[i, result.columns.get_loc('evidence')] = ' '.join(map(str, opts[m]))
        test_oof.append(margins[m] if m else None)
        print('Completed outer fold', j, 'margin', test_oof[-1], flush=True)
    means = np.average(diagnostics, axis=0, weights=weights)
    m = int(np.argmax(means - np.r_[0., np.full(len(margins) - 1, .003)]))
    final_fit = np.arange(len(train))
    held = np.arange(len(train), len(questions))
    if m:
        for i, opts in zip(held, predict(fit_model(final_fit), held)):
            result.iat[i, result.columns.get_loc('evidence')] = ' '.join(map(str, opts[m]))
    assert result.answer.equals(base.answer)
    cv_file = out / 'two-hop-proof-oof.csv'
    test_file = out / 'two-hop-proof.csv'
    result.loc[train.index].to_csv(cv_file)
    result.loc[test.index].to_csv(test_file)
    assert test.index.equals(read(data / 'sample_submission.csv').index)
    assert not submission.validate_rows(submission.read_csv(test_file, ['qid', 'answer', 'evidence'], exact=True),
            submission.read_csv(data / 'test.csv', ['qid', 'answer_format']), set(posts.index))
    assert all(str(posts.at[int(v), 'date']) <= test.at[i, 'asked_at'] for i, row in result.loc[test.index].iterrows() for v in row.evidence.split())
    report = dict(baseline=100 * means[0], candidate=score.run(str(cv_file), [str(data / 'train.csv')])[1]['S'],
                  fixed_margins={str(x): 100 * v for x, v in zip(margins, means)}, outer_margins=test_oof,
                  test_margin=margins[m] if m else None, changed_cv=int(base.loc[train.index].evidence.ne(result.loc[train.index].evidence).sum()))
    (out / 'two-hop-proof-metrics.json').write_text(json.dumps(report, indent=2))
    print('Validated all 400 rows and publication dates', flush=True)
    print(report, flush=True)


with threadpool_limits(2):
    run()
