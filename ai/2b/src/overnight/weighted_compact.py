"""Evaluate the weighted adapters at the precision and vocabulary used for deployment."""
import argparse
import json
from pathlib import Path

import pandas as pd

from compare import read
from restricted_reader import adapt_weights, generate_rows

root = Path(__file__).resolve().parent
bundle = root / 'nf4-compact'
source = root / 'kaggle/weighted-output'
questions = pd.concat([read(root / 'data' / f'{part}.csv') for part in ('train', 'test')])

def expected(k):
    names = [json.loads((p / f'four-ids-{k}.json').read_text())
             for p in (source, root / 'kaggle/four-output')]
    assert names[0] == names[1]
    return names[0]

def run(k):
    catalogue = json.loads((root / 'four-catalogue.json').read_text())
    hints = json.loads((root / 'kaggle/witness-input/witness-candidates.json').read_text())
    for qid, row in catalogue.items():
        row['notes'] = hints[qid]['notes'][:4]
    adapter = bundle / f'weighted-adapter-{k}'
    adapt_weights(source / f'four-adapter-{k}', adapter)
    generate_rows(questions, catalogue, expected(k), bundle / 'runtime-model', adapter, bundle / 'tokenizer',
                  json.loads((bundle / 'vocabulary.json').read_text())['ids'], bundle / f'weighted-{k}.jsonl', include_notes=True)

def collect():
    records = []
    for k in range(5):
        rows = [json.loads(s) for s in (bundle / f'weighted-{k}.jsonl').read_text().splitlines()]
        ids = [r['qid'] for r in rows]
        assert len(set(ids)) == len(ids) and set(ids) == set(expected(k))
        records.extend(rows)
    df = pd.DataFrame(records).set_index('qid').loc[questions.index]
    assert len(df) == len(questions) == 1200
    (root / 'weighted-compact-confidence.json').write_text(json.dumps(df[['confidence','margin']].to_dict('index')))
    for part, suffix in [('train', '-oof'), ('test', '')]:
        ids = read(root / 'data' / f'{part}.csv').index
        df.loc[ids, ['answer', 'evidence']].to_csv(root / f'weighted-compact{suffix}.csv')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fold', choices=['0', '1', '2', '3', '4', 'collect'])
    mode = parser.parse_args().fold
    if mode == 'collect':
        collect()
    else:
        run(int(mode))
