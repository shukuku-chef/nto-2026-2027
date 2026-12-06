"""Prepare answer alternatives and their publication references for a numeric reader."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import pandas as pd

from compare import read, score
from focus_grounding import proof_score
from numeric_archive_rank import equal, key


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--limit',type=int,default=18)
    args=parser.parse_args()
    if not 1<=args.limit<=23:
        parser.error('--limit must be between 1 and 23')
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    q=pd.concat([train,test])
    def predictions(name):
        return pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')])
    base=predictions('numeric-archive')
    readers=[predictions(name) for name in ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2',
             'complete-answer-evidence','grounded-support','program','quantities','reread-number-final')]
    likelihood=json.loads((root/'complete-answer-scores.json').read_text())
    number_lists=[json.loads((root/f'{name}.json').read_text()) for name in ('grounded-ranks','witness-ranks')]
    intervals=[json.loads((root/f'{name}.json').read_text()) for name in
               ('duration-posterior','linked-intervals','interval-proposals')]
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    plans=json.loads((root/'checks/planned-search-lists.json').read_text())
    results={}
    summary=defaultdict(Counter)
    for qid, row in q[q.answer_format=='number'].iterrows():
        old=base.loc[qid]
        old_refs=[int(p) for p in old.evidence.split()]
        votes=Counter()
        reader_refs=defaultdict(list)
        for reader in readers:
            a=key(reader.at[qid,'answer'])
            if a and a!='skip':
                votes[a]+=.27
                reader_refs[a].extend(int(p) for p in reader.at[qid,'evidence'].split()[:3])
        scores=likelihood[qid]
        ranking=sorted(zip(scores['options'],scores['logits']),key=lambda z:z[1],reverse=True)
        lists=[ranking,*[src.get(qid,[]) for src in number_lists],
               *[list(src.get(qid,{}).items()) for src in intervals]]
        candidate_pairs={}
        for j,(items,weight) in enumerate(zip(lists,(2.3,1.3,1.2,2.1,1.7,1.4))):
            for rank,(raw,detail) in enumerate(items[:25]):
                a=key(raw)
                if a and a!='skip':
                    votes[a]+=weight/(3+rank)
                    if j>=3:
                        strength=weight/(3+rank)
                        if strength>candidate_pairs.get(a,(0,None))[0]:
                            candidate_pairs[a]=(strength,detail[1:])
        original=key(old.answer)
        values=[original] if original and original!='skip' else []
        for a in sorted(votes,key=votes.get,reverse=True):
            if len(values)>=args.limit:
                break
            if not any(equal(a,b) for b in values):
                values.append(a)
        packet=dict(question=row.question,unit=row.unit,format='number',date=row.asked_at)
        alternatives=[]
        for a in values:
            if a=='no_info':
                refs=[]
            elif a==original:
                refs=old_refs
            elif a in candidate_pairs:
                refs=list(dict.fromkeys([*candidate_pairs[a][1],*reader_refs[a],*old_refs]))[:5]
            else:
                pool=list(dict.fromkeys([*reader_refs[a],*old_refs,*plans[qid]['rank'][:12]]))
                source=posts.loc[pool]
                ranked=[]
                for j,post in enumerate(source.itertuples()):
                    assert str(post.date)<=row.asked_at
                    support=proof_score(a,packet,[{'date':str(post.date),'text':post.text}])
                    if support>=.48:
                        ranked.append((support,-j,post.Index))
                ranked.sort(reverse=True)
                refs=list(dict.fromkeys([*(p for _,_,p in ranked[:2]),*reader_refs[a],*old_refs]))[:5]
            assert all(str(posts.at[p,'date'])<=row.asked_at for p in refs)
            pair=candidate_pairs[a][1] if a in candidate_pairs else []
            alternatives.append(dict(answer=a,evidence=refs,pair=pair))
        if qid in gold:
            item=gold[qid]
            row_stats=summary[item['level']]
            w=item['_w']
            row_stats['count']+=1
            row_stats['weight']+=w
            row_stats['answer']+=w*equal(old.answer,item['answer'])
            row_stats['choice']+=w*any(equal(a['answer'],item['answer']) for a in alternatives)
            row_stats['proof']+=w*any(equal(a['answer'],item['answer']) and
                                     (item['answer']=='no_info' or set(a['evidence'])&set(item['_G']))
                                     for a in alternatives)
        results[qid]=alternatives
    args.output.write_text(json.dumps(results,ensure_ascii=False))
    for level,stats in summary.items():
        print(level,int(stats['count']),*[round(100*stats[k]/stats['weight'],2) for k in ('answer','choice','proof')],flush=True)
    print(len(results),'numeric questions',flush=True)


if __name__=='__main__':
    run()
