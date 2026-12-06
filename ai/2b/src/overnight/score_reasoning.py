"""Measure the reasoning pass on questions held out from the reader that produced the shortlist."""
import argparse
import json
from pathlib import Path

from compare import compare, read, score

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('predictions',type=Path)
parser.add_argument('--reference',default='three-source-metric')
parser.add_argument('--partial',action='store_true')
parser.add_argument('--tag',default='')
args=parser.parse_args()
base=root/f'{args.reference}-oof.csv'
baseline=read(base)
plan=json.loads((root/'kaggle/reasoning-input/reasoning-input.json').read_text())
planned={r['qid'] for r in plan}
raw=args.predictions
rows=[json.loads(line) for line in raw.read_text().splitlines()]
actual={r['qid'] for r in rows}
assert rows and len(actual)==len(rows) and actual<=planned
if args.partial:
    planned=actual
else:
    assert actual==planned
used=[r for r in rows if r['result']]
exact=baseline.copy()
for r in used:
    ans,ev,_=r['result']
    qid=r['qid']
    sources=list(dict.fromkeys(ev.split()+baseline.at[qid,'evidence'].split()))[:5]
    exact.loc[qid]=[ans,' '.join(sources) if ans!='no_info' else '']
suffix=('-'+args.tag if args.tag else '')+('-partial' if args.partial else '')
path=root/f'checks/structured-pilot-{args.reference}{suffix}-oof.csv'
exact.loc[baseline.index.intersection(planned)].to_csv(path)
compare(base,path)
items,n = score.run(str(path),[str(root/'data/train.csv')],subset=True)
report={'reference':args.reference,'n':len(rows),'valid_outputs':len(used),'with_calculator':sum(r['result'][2] for r in used),
        'mean_generated_tokens':sum(r['tokens'] for r in rows)/len(rows),'scores':n}
(root/f'checks/structured-pilot-{args.reference}{suffix}-metrics.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='scores'},n['S'])
