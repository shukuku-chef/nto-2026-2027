"""Build and validate numerical hypotheses with explicit quantities and units."""
from collections import defaultdict
from itertools import combinations
import json
from math import isfinite, log1p
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
import submission
from focus_grounding import stems
from number_words import mentions
from quantities import factor, numbers, written
from split_by_ids import reader_folds

UNITS = re.compile(r'^\s*(?P<scale>млрд|млн|миллион\w*|миллиард\w*|тыс\w*\.?)?\s*(?P<unit>'
                   r'руб(?:л\w*)?\.?|₽|куб\.\s*м\.?|кубометр\w*|м³|кв\.\s*м\.?|квадратн\w*\s+метр\w*|м²|'
                   r'килограмм\w*|кг\b|тонн\w*|км\b|километр\w*|метр\w*|литр\w*|процент\w*|%|'
                   r'день\b|дня\b|дней\b|сут\w*|час\w*|минут\w*|секунд\w*|недел\w*|месяц\w*|год\w*|лет\b|'
                   r'людей|челове\w*|участник\w*|жител\w*|посетител\w*|билет\w*|пассажир\w*|рейс\w*|штук\w*|мест\w*)')
TAGS = [(re.compile(p), name) for p, name in (
    (r'руб|₽', 'money'), (r'куб|м³', 'volume'), (r'кв\.|квадрат|м²', 'area'), (r'кг|килограмм', 'mass_kg'),
    (r'тонн', 'mass_t'), (r'км|километр', 'distance_km'), (r'метр', 'distance_m'), (r'литр', 'liquid'),
    (r'процент|%', 'percent'), (r'день|дня|дней|сут', 'days'), (r'час', 'hours'), (r'минут', 'minutes'),
    (r'секунд', 'seconds'), (r'недел', 'weeks'), (r'месяц', 'months'), (r'год|лет', 'years'),
    (r'билет', 'ticket'), (r'рейс', 'trip'))]
DAY = re.compile(r'среднесуточ|в среднем за (?:один )?день|в сутки|за сутки')
AVG = re.compile(r'в среднем|средн(?:ий|ей|яя|ее|ие|юю|его)')
TOTAL = re.compile(r'суммар|вместе|всего|общ[еёиуя]|совокупн')
RATE = re.compile(r'за (?:один |одну |одного )?(?:билет|рейс|поездк|штук)|с каждо|по цене|за единиц')
SHARE = re.compile(r'дол[яиюе]|како[йяую] процент|сколько процентов')


def tag(raw):
    for rule, name in TAGS:
        if rule.search(raw):
            return name
    return 'count'


def quantities(text):
    raw = [(written.get(m[0]) or float(m[0].replace(' ', '').replace(',', '.')), m.start(), m.end())
           for m in numbers.finditer(text) if m[0] not in written or written[m[0]] > 0]
    raw.extend(mentions(text))
    output = {}
    for value, start, end in raw:
        suffix = UNITS.match(text[end:end + 75])
        if suffix and isfinite(value) and value > 0:
            unit = tag(suffix['unit'])
            value *= factor(suffix['scale'] or '')
            stop = end + suffix.end()
            output.setdefault((start, stop, unit), (value, start, stop, unit))
    return sorted(output.values(), key=lambda row: (row[1], -(row[2] - row[1])))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def equal(answer, target):
    return score.correct(score.norm(answer, 'number')[0], score.norm(target, 'number')[0], 'number')


def programs(row, article):
    question = row.question.lower().replace('ё', 'е')
    desired = tag(row.unit.lower())
    mode = [bool(rx.search(question)) for rx in (DAY, AVG, TOTAL, SHARE)]
    if not any(mode):
        return []
    period = [rec[0] for rec in quantities(question) if rec[3] == 'days' and 1 < rec[0] <= 366]
    wanted = stems(question)
    results = []
    for paragraph in re.split(r'\n+|(?<=[!?])\s+|(?<=\.)\s+(?=[А-ЯA-Z«])', article.text.replace('\xa0', ' ')):
        paragraph = paragraph.lower().replace('ё', 'е')
        words = stems(paragraph)
        overlap = len(wanted & words)
        if overlap < 2 or not (parts := quantities(paragraph)):
            continue
        same = [p for p in parts if p[3] == desired]
        if mode[0] and desired != 'days':
            day_spans = [p[0] for p in parts if p[3] == 'days' and 1 < p[0] <= 366
                         and re.search(r'\b(?:за|в течение)\s*$', paragraph[max(0, p[1] - 14):p[1]])]
            for days in dict.fromkeys([*period, *day_spans]):
                for value, start, stop, _ in same:
                    results.append((value / days, 'day_rate', overlap, len(period) == 1, (value, days)))
        if mode[1] or mode[2]:
            for n in (3, 4):
                for start in range(max(0, len(same) - n + 1)):
                    chain = same[start:start + n]
                    increments = [paragraph[left[2]:right[1]] for left, right in zip(chain, chain[1:])]
                    if any(len(part) > 40 or not re.search(r'[,;—]|\bи\b', part) for part in increments):
                        continue
                    values = tuple(rec[0] for rec in chain)
                    if len(set(values)) < 2:
                        continue
                    if mode[1]:
                        results.append((sum(values) / len(values), 'mean', overlap, False, values))
                    if mode[2]:
                        results.append((sum(values), 'sum', overlap, False, values))
        if mode[2] and desired == 'money':
            all_counts = [p for p in parts if p[3] in ('ticket', 'trip') and 1 < p[0] <= 500]
            for value, start, stop, _ in same:
                if RATE.search(paragraph[stop:stop + 45]):
                    for count, first, last, _ in all_counts:
                        if abs(start - first) < 140:
                            results.append((value * count, 'product', overlap, False, (value, count)))
        if mode[3] and desired == 'percent':
            for first, last in combinations(parts, 2):
                if first[3] == 'percent' or first[3] != last[3]:
                    continue
                connector = paragraph[first[2]:last[1]]
                if len(connector) < 100 and re.search(r'\b(?:из них|в том числе|из которых)\b', connector) and first[0] > last[0]:
                    results.append((100 * last[0] / first[0], 'share', overlap, False, (last[0], first[0])))
    return results


def run():
    train, test = (read(data / f'{part}.csv') for part in ('train', 'test'))
    q = pd.concat([train, test])
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    base = pd.concat([read(root / f'numeric-archive{s}.csv') for s in ('-oof', '')]).loc[q.index]
    named = json.loads((root / 'checks/numeric-choice-event-candidates.json').read_text())
    rankings = [json.loads((root / 'checks' / f'{name}-search-lists.json').read_text()) for name in ('planned', 'passage')]
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['date', 'post_id', 'text']).set_index('post_id')
    vectors = np.load(next(inputs.rglob('portable-evaluation.json')).parent / 'reference/2b/e5-vectors.npy', mmap_mode='r')
    methods = ('day_rate', 'mean', 'sum', 'product', 'share')
    collections, summary = {}, defaultdict(lambda: np.zeros(7))
    for i, row in enumerate(q.itertuples()):
        key = row.Index
        if row.answer_format != 'number':
            continue
        baseline = base.loc[key]
        earlier = list(map(int, baseline.evidence.split()))
        catalog = named.get(key, [])
        ids = list(dict.fromkeys([*earlier, *(p for table in rankings for p in table[key]['rank'][:12]),
                                 *(p for choice in catalog[:8] for p in choice['evidence'][:1])]))[:31]
        options = [baseline.answer, *[a['answer'] for a in catalog]]
        rows = {}
        current = dict(answer=baseline.answer, evidence=earlier)
        old_score = score.score_item(gold[key], current)['s'] if key in gold else 0.
        positions = posts.index.get_indexer(ids)
        similarity = vectors[len(q) + positions] @ vectors[i]
        for rank, (pid, post) in enumerate(zip(ids, posts.iloc[positions].itertuples())):
            assert str(post.date) <= row.asked_at
            for value, method, overlap, from_query, operands in programs(row, post):
                value /= factor(row.unit)
                if not 0 < value < 1e15:
                    continue
                value = format(value, '.11g')
                if any(equal(value, answer) for answer in options):
                    continue
                evidence = list(dict.fromkeys([pid, *earlier]))[:5]
                stats = [*[(method == name) for name in methods], overlap, from_query, log1p(abs(float(value))),
                         similarity[rank], 1 / (1 + rank), pid in earlier, len(operands)]
                candidate = dict(answer=value, evidence=evidence, operation=method, operands=operands)
                delta = score.score_item(gold[key], candidate)['s'] - old_score if key in gold else 0.
                priority = overlap + 2 * similarity[rank] + 1 / (1 + rank) + from_query
                if value not in rows or priority > rows[value][0]:
                    rows[value] = (priority, stats, delta, candidate)
        choices = sorted(rows.values(), key=lambda r: r[0], reverse=True)[:12]
        if choices:
            collections[i] = choices
        if key in gold:
            item = gold[key]
            expected = item['answer']
            known = any(equal(a, expected) for a in options)
            matches = [r for r in choices if equal(r[3]['answer'], expected)]
            pair = any(set(rec[3]['evidence']) & set(item['_G']) for rec in matches)
            for level in ('all', item['level']):
                summary[level] += item['_w'] * np.asarray([1, known, known or bool(matches), bool(choices), len(choices), pair,
                       max([0., *[rec[2] for rec in choices]])])
    coverage = {k: dict(zip(('coverage_before', 'coverage_after', 'has_addition', 'mean_new_choices', 'new_with_evidence', 'oracle_delta'), (v[1:] / v[0]).tolist()))
                for k, v in summary.items()}
    print(coverage, flush=True)
    result = base.copy()
    groups = read(data / 'train_groups.csv').loc[train.index, 'group']
    folds = reader_folds(train, groups, source / 'kaggle/four-output')
    folds.append((np.arange(len(train)), np.arange(len(train), len(q))))
    selected = 0
    for fit, hold in folds:
        take = [i for i in fit if i in collections]
        if not take:
            continue
        x = []
        y = []
        weight = []
        for i in take:
            for _, stats, delta, _ in collections[i]:
                x.append(stats)
                y.append(delta)
                weight.append(np.sqrt(gold[q.index[i]]['_w'] / len(collections[i])))
        model = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=6, min_samples_leaf=20,
                    l2_regularization=7, random_state=42).fit(x, y, sample_weight=weight)
        for i in hold:
            if i not in collections:
                continue
            choices = collections[i]
            delta = model.predict([item[1] for item in choices])
            best = int(delta.argmax())
            if delta[best] > .16:
                rec = choices[best][3]
                result.loc[q.index[i]] = rec['answer'], ' '.join(map(str, rec['evidence']))
                selected += i < len(train)
    previous, valid, prediction = (out / f'quantity-rules-{part}.csv' for part in ('base-oof', 'oof', 'test'))
    base.loc[train.index].to_csv(previous)
    result.loc[train.index].to_csv(valid)
    result.loc[test.index].to_csv(prediction)
    assert test.index.equals(read(data / 'sample_submission.csv').index)
    assert not submission.validate_rows(submission.read_csv(prediction, ['qid','answer','evidence'], exact=True),
                            submission.read_csv(data / 'test.csv', ['qid','answer_format']), set(posts.index))
    assert all(str(posts.at[int(p), 'date']) <= test.at[qid, 'asked_at']
               for qid, row in result.loc[test.index].iterrows() for p in row.evidence.split())
    options = {q.index[i]: [rec[3] for rec in choices] for i, choices in collections.items()}
    (out / 'quantity-rules-candidates.json').write_text(json.dumps(options))
    metrics = dict(coverage=coverage, selected_cv=int(selected),
                    base=score.run(str(previous), [str(data / 'train.csv')])[1]['S'],
                    challenger=score.run(str(valid), [str(data / 'train.csv')])[1]['S'])
    (out / 'quantity-rules-metrics.json').write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)


with threadpool_limits(2):
    run()
