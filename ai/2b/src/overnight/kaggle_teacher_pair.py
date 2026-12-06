"""Compare grounded predictions from two teachers on their shared validation questions."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0] = [str(root),str(data)]
import score
from calculation_proof import contains_number, verify_formula
from focus_grounding import choose_grounded

RUNS = ('nto-2b-private-cpu-moe-pilot','nto-2b-private-cpu-moe-36')


def load(name):
    p = next(p for p in inputs.rglob('cpu-moe-predictions.jsonl') if name in p.parts)
    packets = json.loads(p.with_name('cpu-moe-packets.json').read_text())
    records = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    assert [r['qid'] for r in records] == [r['qid'] for r in packets[:len(records)]]
    return {r['qid']:(p,r) for p,r in zip(packets,records)}


def table(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')


def same(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def guarded(packet, record, previous, posts):
    if not record['result']:
        return previous,previous,False
    answer,refs,program = record['result']
    allowed = {str(r['id']):r for r in packet['posts']}
    chosen = refs.split()
    assert len(chosen)<=5 and len(set(chosen))==len(chosen)
    assert set(chosen)<=set(allowed)
    assert all(allowed[p]['date']<=packet['date'] for p in chosen)
    raw = dict(answer=answer,evidence=chosen)
    found = {int(p):allowed[p] for p in chosen}
    if program:
        valid = verify_formula(record['text'],packet,chosen)
    else:
        valid = contains_number(answer,packet['unit'],found)
    old_context = [dict(date=str(posts.at[int(p),'date']),text=posts.at[int(p),'text']) for p in previous['evidence']]
    if valid and found and choose_grounded(answer,previous['answer'],packet,list(found.values()),old_context,program):
        merged = list(dict.fromkeys([*chosen,*previous['evidence']]))[:5]
        return raw,dict(answer=answer,evidence=merged),True
    return raw,previous,False


def run():
    old = table(root/'numeric-archive-oof.csv')
    groups = table(data/'train_groups.csv').group
    posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    gold = {item['id']:item for item in score.load_gold([str(data/'train.csv')])}
    archive = json.loads((root/'checks/numeric-choice-event-candidates.json').read_text())
    left,right = map(load,RUNS)
    order = [k for k in left if k in right]
    assert order and order == [k for k in right if k in left]
    methods = ('baseline','3.5_direct','3.5_guarded','3.6_direct','3.6_guarded','agreement','oracle')
    totals = np.zeros(len(methods))
    by_story = defaultdict(lambda:np.zeros(len(methods)+1))
    weighted_count = 0.
    candidates = []
    new_correct = [0.,0.]
    for key in order:
        packet,a = left[key]
        b_packet,b = right[key]
        assert packet==b_packet
        previous = dict(answer=old.at[key,'answer'],evidence=old.at[key,'evidence'].split())
        item = gold[key]
        a_raw,a_pick,a_ok = guarded(packet,a,previous,posts)
        b_raw,b_pick,b_ok = guarded(packet,b,previous,posts)
        if a_ok and b_ok and same(a_pick['answer'],b_pick['answer']) and same(b_pick['answer'],a_pick['answer']):
            citations = list(dict.fromkeys([*a_raw['evidence'],*b_raw['evidence'],*previous['evidence']]))[:5]
            agreement = dict(answer=a_pick['answer'],evidence=citations)
        else:
            agreement = previous
        options = [previous,a_raw,a_pick,b_raw,b_pick,agreement]
        values = [score.score_item(item,r)['s'] for r in options]
        values.append(max(values[0],values[2],values[4],values[5]))
        w = item['_w']
        weighted_count += w
        totals += w*np.asarray(values)
        by_story[groups.at[key]] += w*np.r_[1.,np.asarray(values)-values[0]]
        old_options = [o['answer'] for o in archive.get(key,[])]+[previous['answer']]
        for k,(trusted,ok,record) in enumerate(((a_pick,a_ok,a),(b_pick,b_ok,b))):
            correct = same(trusted['answer'],item['answer'])
            novel = all(not same(trusted['answer'],v) for v in old_options)
            if ok and correct and novel:
                new_correct[k] += w
                candidates.append(dict(qid=key,teacher=k+1,proposed=trusted,raw=record['text']))
    blocks = np.array(list(by_story.values()))
    draws = np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))
    boot = blocks[draws].sum(1)
    intervals = 100*np.quantile(boot[:,1:]/boot[:,:1],[.025,.975],axis=0).T
    result = dict(n=len(order),stories=len(blocks),scores=dict(zip(methods,(100*totals/weighted_count).tolist())),
                  deltas_ci=dict(zip(methods,intervals.tolist())),new_correct_weights=new_correct,
                  available=[len(left),len(right)])
    print(result,flush=True)
    (out/'teacher-pair-metrics.json').write_text(json.dumps(result,indent=2))
    (out/'teacher-pair-novel.json').write_text(json.dumps(candidates,ensure_ascii=False))


run()
