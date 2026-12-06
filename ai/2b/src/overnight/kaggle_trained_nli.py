"""Train a Russian evidence reader to choose the higher-scoring numeric answer."""
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
from focus_grounding import stems
from split_by_ids import reader_folds

MODEL = 'cointegrated/rubert-base-cased-nli-threeway'
REVISION = '920cbb52ef830e94461bf141ec2119979b6049e2'


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def excerpt(text, question):
    query = stems(question)
    snippets = re.split(r'(?<=[.!?])\s+|\n+', text)
    chosen = sorted(range(len(snippets)), key=lambda i: len(stems(snippets[i]) & query) / (1 + len(snippets[i]) / 300), reverse=True)[:2]
    return ' '.join(snippets[i][:210] for i in sorted(chosen))


def run():
    torch.set_num_threads(4)
    torch.manual_seed(1763)
    rng = np.random.default_rng(1763)
    train = read(data / 'train.csv')
    groups = read(data / 'train_groups.csv').loc[train.index, 'group']
    base = read(root / 'numeric-archive-oof.csv')
    fit, held = reader_folds(train, groups, source / 'kaggle/four-output')[0]
    gold = {g['id']: g for g in score.load_gold([str(data / 'train.csv')])}
    catalog = json.loads((root / 'checks/numeric-choice-event-candidates.json').read_text())
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['date', 'post_id', 'text']).set_index('post_id')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).eval()
    model.requires_grad_(False)
    prefix = torch.ao.quantization.quantize_dynamic(model.bert.encoder.layer[:10], {torch.nn.Linear}, dtype=torch.qint8)
    model.bert.encoder.layer = torch.nn.ModuleList([*prefix, *model.bert.encoder.layer[10:]])
    model.bert.encoder.layer[-2:].requires_grad_(True)
    model.bert.pooler.requires_grad_(True)
    model.classifier.requires_grad_(True)
    assert model.config.label2id == {'contradiction': 1, 'entailment': 0, 'neutral': 2}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=.015)
    cases = {}
    for i, row in enumerate(train.itertuples()):
        qid = row.Index
        proposed = catalog.get(qid, [])
        if not proposed:
            continue
        old = base.loc[qid]
        current = dict(answer=old.answer, evidence=list(map(int, old.evidence.split())), pair=[])
        candidates = [current, *[r for r in proposed if r['answer'] != old.answer][:8]]
        if len(candidates) < 2:
            continue
        documents, claims = [], []
        for guess in candidates:
            ids = list(dict.fromkeys([*guess['pair'], *guess['evidence']]))[:2]
            parts = []
            for p in ids:
                post = posts.loc[p]
                assert str(post.date) <= row.asked_at
                parts.append(f'{post.date}. {excerpt(post.text, row.question)}')
            hypothesis = f'{row.asked_at}. {row.question} Ответ: {guess["answer"]} {row.unit}.'
            if 'dates' in guess:
                hypothesis += ' Даты событий: ' + ', '.join(guess['dates']) + '.'
            documents.append(' '.join(parts))
            claims.append(hypothesis)
        batch = tokenizer(documents, claims, max_length=208, truncation=True, padding=True, return_tensors='pt')
        utility = [score.score_item(gold[qid], option)['s'] for option in candidates]
        cases[i] = (batch, candidates, utility)
    train_ids = [i for i in fit if i in cases]
    held_ids = [i for i in held if i in cases]
    print('Prepared', len(train_ids), 'training and', len(held_ids), 'held questions', flush=True)
    assert set(groups.iloc[train_ids]).isdisjoint(groups.iloc[held_ids])

    def logits(batch):
        result = model(**batch).logits
        return result[:, 0] - result[:, 1]

    def evaluate():
        model.eval()
        rows = []
        with torch.inference_mode():
            for i in held_ids:
                batch, candidates, utility = cases[i]
                values = logits(batch).cpu().numpy() - .28 * np.log1p(np.arange(len(candidates)))
                top = int(values.argmax())
                guard = top if values[top] - values[0] > .95 else 0
                qid = train.index[i]
                rows.append(dict(qid=qid, options=candidates, utility=utility, logits=values.tolist(), top=top, guard=guard))
        weight = np.array([gold[r['qid']]['_w'] for r in rows])
        values = np.array([[r['utility'][j] for j in (0, r['top'], r['guard'])] for r in rows])
        metric = dict(zip(('incumbent', 'direct', 'guarded'), (100 * np.average(values, axis=0, weights=weight)).tolist()))
        metric['n'] = len(rows)
        metric['changes'] = sum(r['guard'] != 0 for r in rows)
        per_story = {}
        for r, w, val in zip(rows, weight, values):
            result = per_story.setdefault(groups.at[r['qid']], np.zeros(2))
            result += w * np.array([1., val[2] - val[0]])
        buckets = np.array(list(per_story.values()))
        boot = buckets[np.random.default_rng(42).integers(len(buckets), size=(2000, len(buckets)))].sum(1)
        metric['interval'] = (100 * np.quantile(boot[:, 1] / boot[:, 0], [.025, .975])).tolist()
        return metric, rows

    metrics = {}
    for epoch in range(3):
        if epoch:
            model.train()
            for layer in prefix:
                layer.eval()
            model.bert.embeddings.eval()
            started = time.monotonic()
            optimizer.zero_grad()
            for j, i in enumerate(rng.permutation(train_ids), 1):
                batch, _, utility = cases[i]
                predicted = logits(batch).log_softmax(0)
                target = (torch.tensor(utility, dtype=torch.float32) * 4.5).softmax(0)
                weight = np.sqrt(gold[train.index[i]]['_w'])
                loss = -(predicted * target).sum() * weight / 4
                assert torch.isfinite(loss)
                loss.backward()
                if j % 4 == 0 or j == len(train_ids):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                    optimizer.step()
                    optimizer.zero_grad()
                if j == 1 or j % 40 == 0:
                    print('Epoch', epoch, 'trained', j, 'seconds', round(time.monotonic() - started), flush=True)
        metrics[epoch], rows = evaluate()
        print(epoch, metrics[epoch], flush=True)
        (out / f'trained-nli-{epoch}-held.json').write_text(json.dumps(rows, ensure_ascii=False))
        (out / 'trained-nli-metrics.json').write_text(json.dumps(metrics, indent=2))
    weights = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters() if p.requires_grad}
    from safetensors.torch import save_file
    save_file(weights, out / 'trained-nli-fold0.safetensors')


run()
