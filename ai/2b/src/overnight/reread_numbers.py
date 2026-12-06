"""Re-read dates and quantities after the other readers have selected supporting posts."""
import json
import sys
import pandas as pd
from restricted_reader import adapt_weights,generate_rows
from compare import read
from pathlib import Path

root=Path(__file__).resolve().parent
bundle=root/'nf4-compact'
source=root/'kaggle/four-output'
q=pd.concat([read(root/'data'/f'{s}.csv') for s in ('train','test')])
def both(name):
    return pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]).loc[q.index]
best=both('three-source-metric')
readers=[both('cloud-restricted4'+view) for view in ('','-v1','-v2')]
target=q.answer_format.isin(['number','date'])
def generate(k):
    cat=json.loads((root/'four-catalogue.json').read_text())
    hints=json.loads((root/'arithmetic-hints.json').read_text())
    pairs=json.loads((root/'linked-intervals.json').read_text())
    calendar=both('event-token-durations')
    dates=pd.read_parquet(root/'data/corpus.parquet',columns=['post_id','date']).set_index('post_id').date
    for i,rec in cat.items():
        rec['answer']=best.at[i,'answer']
        docs=best.at[i,'evidence'].split()
        notes=[s for s in hints.get(i,[]) if '(' in s][:3]
        answers=[r.at[i,'answer'] for r in readers]
        if i in pairs:
            interval_docs=calendar.at[i,'evidence'].split()[:2]
            docs=list(dict.fromkeys([*docs[:2],*interval_docs,*docs]))[:5]
            extra=[a for a,(_,left,right) in pairs[i].items() if str(left) in docs and str(right) in docs]
            answers.extend([calendar.at[i,'answer'],*extra[:2]])
            for value in extra[:2]:
                _,l,r=pairs[i][value]
                notes.insert(0,f'{dates.at[l]} и {dates.at[r]}: {value} {q.at[i,"unit"]}')
        rec.update(evidence=' '.join(docs),candidates=list(dict.fromkeys([rec['answer'],*answers,*rec['candidates']]))[:10],notes=notes[:4])
    ids=[i for i in json.loads((source/f'four-ids-{k}.json').read_text()) if target.at[i]]
    adapter=bundle/f'adapter-{k}'
    adapt_weights(source/f'four-adapter-{k}',adapter)
    generate_rows(q,cat,ids,bundle/'runtime-model',adapter,bundle/'tokenizer',
                  json.loads((bundle/'vocabulary.json').read_text())['ids'],bundle/f'reread-number-{k}.jsonl',include_notes=True)

def collect():
    entries=[]
    for k in range(5):
        rows=[json.loads(s) for s in (bundle/f'reread-number-{k}.jsonl').read_text().splitlines()]
        expected=[i for i in json.loads((source/f'four-ids-{k}.json').read_text()) if target.at[i]]
        assert len(rows)==len(expected) and set(expected)=={r['qid'] for r in rows}
        entries.extend(rows)
    changes=pd.DataFrame(entries).set_index('qid')
    out=readers[0].copy()
    out.loc[changes.index,['answer','evidence']]=changes[['answer','evidence']]
    confidence=json.loads((root/'cloud-restricted4-confidence.json').read_text())
    confidence.update(changes[['confidence','margin']].to_dict('index'))
    (root/'reread-number-confidence.json').write_text(json.dumps(confidence))
    for part,s in [('train','-oof'),('test','')]:
        ids=read(root/'data'/f'{part}.csv').index
        out.loc[ids].to_csv(root/f'reread-number{s}.csv')
def finalize():
    extra=both('reread-number-ranked')
    out=best.copy()
    out.loc[target]=extra.loc[target]
    for part,s in [('train','-oof'),('test','')]:
        ids=read(root/'data'/f'{part}.csv').index
        out.loc[ids].to_csv(root/f'reread-number-final{s}.csv')
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='collect':collect()
    elif mode=='finalize':finalize()
    else:generate(int(mode))
