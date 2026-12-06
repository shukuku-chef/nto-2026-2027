"""Score generated numbers and dates on the original grouped holdout."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

from compare import compare, read, score
from quantities import dates as date_mentions, numbers, written
from calculation_proof import contains_number, verify_formula

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('predictions', type=Path, help='A JSONL result or a directory of downloaded results')
parser.add_argument('--after', type=float, default=0)
parser.add_argument('--pilot',choices=('calculation','moe'),default='calculation')
parser.add_argument('--result-dir',type=Path,default=root/'checks')
parser.add_argument('--input-bundle',type=Path,help='The exact pilot ZIP used in Colab')
parser.add_argument('--baseline',type=Path,help='Optional replacement OOF predictions')
parser.add_argument('--partial',action='store_true',help='Score only the completed prefix of the pilot')
parser.add_argument('--skip-prefix',type=int,default=0,help='Exclude the first N delivered rows from all scores')
parser.add_argument('--focused',action='store_true',help='Also compare local clause support of the answers')
args = parser.parse_args()
baseline_name = 'colab-calc-base.csv' if args.pilot=='calculation' else 'colab-moe-base.csv'
filename = 'nto2b-calculation-107' if args.pilot=='calculation' else 'nto2b-moe-32'
base = read(args.baseline or root/'checks'/baseline_name)
archive_name=f'nto2b-colab-{args.pilot}.zip'
bundle=args.input_bundle or root/'checks'/archive_name
if args.input_bundle is None and not bundle.is_file():
    bundle=Path('/tmp')/archive_name
with ZipFile(bundle) as archive:
    packets = {r['qid']:r for r in json.loads(archive.read('held.json'))}
if args.baseline:
    base=base.loc[list(packets)]
else:
    assert set(base.index) == set(packets)


def load():
    most_complete=None
    expected=list(packets)
    files=(args.predictions.glob(filename+'*.jsonl') if args.predictions.is_dir()
           else [args.predictions])
    for path in files:
        try:
            if path.stat().st_mtime < args.after:
                continue
            rows = [json.loads(s) for s in path.read_text().splitlines() if s]
            ids=[r['qid'] for r in rows]
            if not rows or ids != expected[:len(rows)]:
                continue
            if len(rows) == len(packets) or args.partial:
                if most_complete is None or len(rows) > len(most_complete):
                    most_complete=rows
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return most_complete


def backed_by_posts(record, packet, refs):
    proposed, _, program = record['result']
    if not refs:
        return False
    sources = [p for p in packet['posts'] if str(p['id']) in refs]
    answer_text = record['text'].partition('|')[0]
    if program:
        operands = [int(n) for n in re.findall(r'@(\d+)', answer_text)]
        if len(operands) == 2:
            return all(1 <= i <= len(packet['posts']) and str(packet['posts'][i-1]['id']) in refs
                       for i in operands)
        return False
    value, valid = score.norm(proposed,packet['format'])
    if not valid or proposed in score.SPECIAL:
        return False
    for source in sources:
        text = source['text'].lower().replace('\xa0',' ')
        when = date.fromisoformat(source['date'])
        if packet['format']=='date':
            if proposed in text or any(d.isoformat()==proposed for d,_,_ in date_mentions(text,when)):
                return True
        else:
            for match in numbers.finditer(text):
                found = written[match[0]] if match[0] in written else float(match[0].replace(' ','').replace(',','.'))
                if score.correct(float(found),value,'number'):
                    return True
    return False


rows = load()
if args.partial and rows is None:
    raise SystemExit('No verified pilot prefix found')
while rows is None:
    time.sleep(35)
    rows = load()
if not 0<=args.skip_prefix<len(rows):
    parser.error('--skip-prefix must leave a nonempty scored sample')
rows=rows[args.skip_prefix:]

from submission import valid_answer

base=base.loc[[r['qid'] for r in rows]]
variants = {name:base.copy() for name in ('direct','grounded','grounded_extended')}
if args.focused:
    import pandas as pd
    from focus_grounding import choose_grounded
    corpus=pd.read_parquet(root/'data/corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    variants['grounded_focus']=base.copy()
valid_rows = 0
programs = 0
for r in rows:
    qid = r['qid']
    p = packets[qid]
    if not r['result']:
        continue
    ans, evidence, is_program = r['result']
    ids = evidence.split()
    sources = {str(d['id']):d['date'] for d in p['posts']}
    assert valid_answer(ans,p['format'])
    assert len(set(ids)) == len(ids) <= 5 and all(sources[k] <= p['date'] for k in ids)
    valid_rows += 1
    programs += int(is_program)
    variants['direct'].loc[qid] = [ans,evidence]
    verified=backed_by_posts(r,p,ids)
    merged = list(dict.fromkeys([*ids,*base.at[qid,'evidence'].split()]))[:5]
    if verified:
        variants['grounded'].loc[qid] = [ans,' '.join(merged)]
    if is_program:
        extended=verify_formula(r['text'],p,ids)
    elif p['format']=='number':
        extra_sources={d['id']:d for d in p['posts'] if str(d['id']) in ids}
        extended=contains_number(ans,p['unit'],extra_sources)
    else:
        extended=verified
    if extended:
        variants['grounded_extended'].loc[qid] = [ans,' '.join(merged)]
        if args.focused:
            recent=[d for d in p['posts'] if str(d['id']) in ids]
            old=[{'text':corpus.at[int(k),'text'],'date':str(corpus.at[int(k),'date'])}
                 for k in base.at[qid,'evidence'].split() if str(corpus.at[int(k),'date'])<=p['date']]
            if choose_grounded(ans,base.at[qid,'answer'],p,recent,old,is_program):
                variants['grounded_focus'].loc[qid]=[ans,' '.join(merged)]

checks = args.result_dir
checks.mkdir(parents=True,exist_ok=True)
stem=f'colab-{args.pilot}'+('-partial' if args.partial else '')
if args.skip_prefix:
    stem+=f'-after-{args.skip_prefix}'
(checks / f'{stem}-output.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
gold_csv=[str(root/'data/train.csv')]
baseline_path=root/'checks'/baseline_name
if args.partial or args.skip_prefix or args.baseline:
    baseline_path=checks/f'{stem}-base.csv'
    base.to_csv(baseline_path)
report = {'rows':len(rows),'valid_rows':valid_rows,'programs':programs,
          'baseline':score.run(str(baseline_path),gold_csv,subset=True)[1]['S']}
for name,pred in variants.items():
    path = checks / f'{stem}-{name}.csv'
    pred.to_csv(path)
    compare(baseline_path,path)
    report[name] = score.run(str(path),gold_csv,subset=True)[1]['S']
(checks / f'{stem}-metrics.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)
