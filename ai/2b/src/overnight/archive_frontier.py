"""Measure what the saved answer and evidence candidates cover on train."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from compare import read, score


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('predictions',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train=read(root/'data/train.csv')
    base=read(root/'numeric-archive-oof.csv')
    variants=[read(path) for path in sorted(args.predictions.glob('*.csv'))]
    assert variants and all(set(t.index)==set(train.index) for t in variants)
    fields=['incumbent','whole_pairs','any_answer_current_sources','any_answer_all_sources',
            'perfect_answer_all_sources','has_correct_answer','has_annotated_source']
    ranked=[json.loads((root/'checks'/name).read_text()) for name in
            ('planned-search-lists.json','passage-search-lists.json')]
    numbers=json.loads((root/'numeric-candidates.json').read_text())
    days=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id']).set_index('post_id').date.astype(str)
    buckets=defaultdict(list)
    detail=[]
    for item in score.load_gold([str(root/'data/train.csv')]):
        qid=item['id']
        fmt=item['answer_format']
        current=base.loc[qid]
        choices=[dict(answer=t.at[qid,'answer'],evidence=t.at[qid,'evidence'].split()) for t in variants]
        choices.insert(0,dict(answer=current.answer,evidence=current.evidence.split()))
        choices.extend(numbers.get(qid,[]))
        candidates={int(p) for c in choices for p in c['evidence']}
        for source in ranked:
            candidates.update(source[qid]['rank'])
        available={p for p in candidates if days.at[p]<=train.at[qid,'asked_at']}
        evidence=[p for p in item['_G'] if p in available][:5]
        truth=score.norm(item['answer'],fmt)[0]
        possible=any(score.correct(score.norm(opt['answer'],fmt)[0],truth,fmt) and
                     score.norm(opt['answer'],fmt)[1] for opt in choices)
        old=score.score_item(item,choices[0])['s']
        whole=max(score.score_item(item,opt)['s'] for opt in choices)
        answer=item['answer'] if possible else current.answer
        keep=score.score_item(item,{'answer':answer,'evidence':current.evidence.split()})['s']
        mix=score.score_item(item,{'answer':answer,'evidence':evidence})['s']
        perfect=score.score_item(item,{'answer':item['answer'],'evidence':evidence})['s']
        row=(item['_w'],old,whole,max(old,keep),max(old,whole,mix,-.175),max(old,perfect),possible,bool(evidence))
        for name in ('all',item['level'],fmt,item['level']+':'+fmt):
            buckets[name].append(row)
        detail.append(dict(qid=qid,level=item['level'],format=fmt,answer_possible=possible,
                           source_possible=bool(evidence),current=old,best_pair=whole,factorized=mix))
    report={}
    for name,rows in buckets.items():
        weight=sum(row[0] for row in rows)
        report[name]=dict(rows=len(rows),**{field:100*sum(row[0]*row[j] for row in rows)/weight
                                           for j,field in enumerate(fields,1)})
    args.output.write_text(json.dumps(report,indent=2))
    pd.DataFrame(detail).to_csv(args.output.with_suffix('.csv'),index=False)
    for name in ('all','heavy','heavy:number','heavy:yesno'):
        row=report[name]
        print(name,*[(k,round(row[k],3)) for k in ('whole_pairs','any_answer_all_sources',
               'perfect_answer_all_sources','has_correct_answer','has_annotated_source')],flush=True)


if __name__=='__main__':
    run()
