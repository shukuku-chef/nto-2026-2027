"""Combine the general question reader with a reader specialized in dates."""
import argparse
import json
from pathlib import Path

from compare import read

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--base', default='three-source-metric')
parser.add_argument('--reader', default='event-durations')
parser.add_argument('--output', default='event-and-evidence')
parser.add_argument('--use-current-duration-answers', action='store_true')
args = parser.parse_args()
duration_questions = set(json.loads((root / 'interval-proposals.json').read_text()))
for suffix in ('-oof', ''):
    base, prior, specialist = [read(root / f'{name}{suffix}.csv') for name in
                              (args.base, 'three-reads-final', args.reader)]
    assert base.index.equals(prior.index) and base.index.equals(specialist.index)
    replaced = specialist.answer.ne(prior.answer)
    if args.use_current_duration_answers:
        replaced = (base.answer.ne(specialist.answer) | prior.evidence.ne(specialist.evidence))
        replaced &= base.index.isin(duration_questions)
    base.loc[replaced] = specialist.loc[replaced]
    base.to_csv(root / f'{args.output}{suffix}.csv')
    print(suffix or 'test', int(replaced.sum()), 'changed durations')
