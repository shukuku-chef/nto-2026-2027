"""Check whether textual entailment improves selection of a numerical answer."""
import json
from math import log1p
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
import submission
from compact_pointer import events
from focus_grounding import proof_score, stems
from split_by_ids import reader_folds

MODEL = 'cointegrated/rubert-base-cased-nli-threeway'
REVISION = '920cbb52ef830e94461bf141ec2119979b6049e2'


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def take_excerpt(text, question):
    wanted = stems(question)
    sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
    order = sorted(range(len(sentences)), key=lambda i: len(stems(sentences[i]) & wanted) / (1 + len(sentences[i]) / 300), reverse=True)[:3]
    return ' '.join(sentences[i][:330] for i in sorted(order))[:730]


def hypothesis(question, answer, unit):
    text = question.strip().rstrip(' ?')
    cost = re.match(r'^сколько\s+(стоил[аио]?|стоит|стоят|будет стоить)\s+(.+)$', text, re.I)
    if cost:
        return f'{cost[2]} {cost[1]} {answer} {unit}.'
    duration = re.match(r'^сколько (?:полных )?(?:дней|месяцев|лет|суток) (прошло|пройд[её]т) (.+)$', text, re.I)
    if duration:
        return f'{duration[2]} {duration[1]} {answer} {unit}.'
    return f'На вопрос «{text}?» ответ: {answer} {unit}.'


def score_pairs(pairs):
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).eval()
    assert model.config.label2id == {'contradiction': 1, 'entailment': 0, 'neutral': 2}
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    result = np.empty((len(pairs), 3), dtype='float32')
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            idx = order[start:start + 16]
            a, b = map(list, zip(*(pairs[i] for i in idx)))
            batch = tokenizer(a, b, max_length=192, truncation='only_first', padding=True, return_tensors='pt')
            result[idx] = model(**batch).logits.softmax(-1).cpu().numpy()
            if start % 640 == 0:
                print('Entailment', start, 'of', len(order), flush=True)
    return result


def run():
    train, test = (read(data / f'{part}.csv') for part in ('train', 'test'))
    q = pd.concat([train, test])
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    base = pd.concat([read(root / f'numeric-archive{s}.csv') for s in ('-oof', '')]).loc[q.index]
    catalog = json.loads((root / 'checks/numeric-choice-event-candidates.json').read_text())
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['date', 'post_id', 'text']).set_index('post_id')
    refs = {}
    def request(text, claim):
        return refs.setdefault((text, claim), len(refs))

    cases = {}
    for i, row in enumerate(q.itertuples()):
        qid = row.Index
        named = catalog.get(qid, [])
        if not named:
            continue
        old = base.loc[qid]
        baseline = dict(answer=old.answer, evidence=list(map(int, old.evidence.split())), pair=[])
        candidates = [baseline, *[c for c in named if c['answer'] != old.answer and c['answer'] not in score.SPECIAL][:10]]
        attrs = []
        packet = dict(question=row.question, unit=row.unit, date=row.asked_at, format='number')
        old_score = score.score_item(gold[qid], baseline)['s'] if qid in gold else 0.
        for rank, guess in enumerate(candidates):
            selected = list(dict.fromkeys([*guess['pair'], *guess['evidence']]))[:3]
            article = [dict(date=str(posts.at[p, 'date']), text=posts.at[p, 'text']) for p in selected]
            assert all(p['date'] <= row.asked_at for p in article)
            claim = hypothesis(row.question, guess['answer'], row.unit)
            snippets = [take_excerpt(a['text'], claim) for a in article]
            qa = [request(s, claim) for s in snippets[:2]]
            directions = []
            if guess['pair'] and len(snippets) >= 2:
                first, last = events(row.question)
                directions = [request(snippet, phrase) for snippet, phrase in zip(snippets, (first, last))]
            strength = proof_score(guess['answer'], packet, article) if article else 0.
            number, _ = score.norm(guess['answer'], 'number')
            stats = [1 / (1 + rank), len(selected), bool(directions), 'dates' in guess, strength,
                     log1p(abs(number)) if isinstance(number, float) else -1.,
                     len(set(guess['evidence']) & set(baseline['evidence']))]
            delta = score.score_item(gold[qid], guess)['s'] - old_score if qid in gold else 0.
            attrs.append((guess, stats, qa, directions, delta))
        cases[i] = attrs
    print('Prepared', len(refs), 'unique premise pairs', flush=True)
    nli = score_pairs(list(refs))
    feats, targets = {}, {}
    for i, records in cases.items():
        def summarize(ids):
            return np.r_[nli[ids].mean(0), nli[ids].max(0)] if ids else np.zeros(6)
        fallback = np.r_[summarize(records[0][2]), summarize(records[0][3])]
        feats[i] = np.asarray([np.r_[stats, np.r_[summarize(qa), summarize(roles)] - fallback]
                               for _, stats, qa, roles, _ in records[1:]], dtype='float32')
        targets[i] = np.asarray([rec[-1] for rec in records[1:]])
    groups = read(data / 'train_groups.csv').loc[train.index, 'group']
    folds = reader_folds(train, groups, source / 'kaggle/four-output')
    folds.append((np.arange(len(train)), np.arange(len(train), len(q))))
    variants = {'features': base.copy(), 'entailment': base.copy()}
    for j, (fit, held) in enumerate(folds):
        ix = [i for i in fit if len(targets.get(i, []))]
        matrix = np.vstack([feats[i] for i in ix])
        values = np.concatenate([targets[i] for i in ix])
        weight = np.concatenate([np.full(len(targets[i]), np.sqrt(gold[q.index[i]]['_w'] / len(targets[i]))) for i in ix])
        for name, mask in [('features', slice(7)), ('entailment', slice(None))]:
            model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=9, min_samples_leaf=45,
                        l2_regularization=9, random_state=42).fit(matrix[:, mask], values, sample_weight=weight / weight.mean())
            variant = variants[name]
            for i in held:
                if not len(targets.get(i, [])):
                    continue
                expected = model.predict(feats[i][:, mask])
                k = int(expected.argmax())
                if expected[k] > .16:
                    option = cases[i][k + 1][0]
                    variant.loc[q.index[i]] = option['answer'], ' '.join(map(str, option['evidence']))
        print('Finished fold', j, flush=True)
    metrics = {}
    for name, frame in [('baseline', base), *variants.items()]:
        held = out / f'numeric-nli-{name}-oof.csv'
        predict = out / f'numeric-nli-{name}.csv'
        frame.loc[train.index].to_csv(held)
        frame.loc[test.index].to_csv(predict)
        assert test.index.equals(read(data / 'sample_submission.csv').index)
        assert not submission.validate_rows(submission.read_csv(predict, ['qid','answer','evidence'], exact=True),
                            submission.read_csv(data / 'test.csv', ['qid','answer_format']), set(posts.index))
        assert all(str(posts.at[int(p), 'date']) <= test.at[qid, 'asked_at']
                   for qid, row in frame.loc[test.index].iterrows() for p in row.evidence.split())
        metrics[name] = score.run(str(held), [str(data / 'train.csv')])[1]['S']
    (out / 'numeric-nli-metrics.json').write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)


with threadpool_limits(3):
    run()
