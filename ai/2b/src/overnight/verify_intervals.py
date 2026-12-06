"""Choose two dated reports that describe the events in a duration question."""
from pathlib import Path
import hashlib
import json
import random
import string

import pandas as pd
import torch
from reader_choices import LetterReader, excerpt

from compare import read

root = Path(__file__).resolve().parent
bundle = root / 'nf4-compact'
sources = [json.loads((root / name).read_text()) for name in ('interval-proposals.json', 'linked-intervals.json')]
proposals = {}
for qid in sources[0]:
    combined = {}
    alternatives = [list(source[qid].items()) for source in sources]
    for i in range(max(map(len, alternatives))):
        for table in alternatives:
            if i < len(table):
                val, pair = table[i]
                combined.setdefault(val, pair)
    proposals[qid] = combined
train, test = [read(root / 'data' / f'{part}.csv') for part in ('train', 'test')]
questions = pd.concat([train, test])
posts = pd.read_parquet(root / 'data/corpus.parquet').set_index('post_id')
baseline = pd.concat([read(root / name) for name in ('three-reads-final-oof.csv', 'three-reads-final.csv')])
checkpoint = root / 'checks/interval-verifier.jsonl'

def inputs(qid, shuffle):
    row = questions.loc[qid]
    options = list(proposals[qid].items())[:8]
    options += [('other', None)]
    seed = int.from_bytes(hashlib.sha256(row.question.encode()).digest()[:8], 'big')
    random.Random(seed + shuffle).shuffle(options)
    evidence = list(dict.fromkeys(pid for _, pair in options if pair for pid in pair[1:]))
    reports = []
    for i, pid in enumerate(evidence, 1):
        post = posts.loc[pid]
        assert str(post.date) <= row.asked_at
        reports.append(f'[{i}] {post.date} {excerpt(post.text, row.question)}')
    options_text = []
    for letter, (value, pair) in zip(string.ascii_uppercase, options):
        if pair:
            a, b = [evidence.index(pid) + 1 for pid in pair[1:]]
            desc = f'[{a}] и [{b}], ответ {value}'
        else:
            desc = 'ни одна из пар не подтверждает оба события'
        options_text.append(f'{letter}. {desc}')
    content = '\n'.join([row.question, 'На дату ' + row.asked_at, *reports,
        'Какая пара публикаций описывает именно два события из вопроса в правильном порядке? Выбери одну букву.',
        *options_text])
    return content, [value for value, _ in options]

def collect():
    predictions = baseline.copy()
    records = [json.loads(s) for s in checkpoint.read_text().splitlines()]
    assert len(records) == len(proposals) == len({r['qid'] for r in records})
    for rec in records:
        qid = rec['qid']
        winner = max(rec['scores'], key=rec['scores'].get)
        if winner == 'other':
            continue
        _, a, b = proposals[qid][winner]
        ids = [str(a), str(b), *baseline.at[qid, 'evidence'].split()]
        predictions.at[qid, 'answer'] = winner
        predictions.at[qid, 'evidence'] = ' '.join(list(dict.fromkeys(ids))[:5])
    for frame, suffix in [(train, '-oof'), (test, '')]:
        predictions.loc[frame.index].to_csv(root / f'interval-verifier{suffix}.csv')

def main():
    done = {json.loads(s)['qid'] for s in checkpoint.read_text().splitlines()} if checkpoint.exists() else set()
    reader = LetterReader(9)
    with torch.inference_mode(), checkpoint.open('a') as out:
        for qid in proposals:
            if qid in done:
                continue
            scores = {}
            for shuffle in range(2):
                prompt, options = inputs(qid, shuffle)
                lp = reader.logits(prompt,len(options)).log_softmax(0).tolist()
                for opt, prob in zip(options, lp):
                    scores[opt] = scores.get(opt, 0) + prob / 2
            out.write(json.dumps({'qid': qid, 'scores': scores}) + '\n')
            out.flush()
    collect()

if __name__ == '__main__':
    main()
