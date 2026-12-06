"""Check whether verified date expressions can recover unparsed numerical outputs."""
from collections import defaultdict
import json
from datetime import date
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0] = [str(root),str(data),str(root/'kaggle/program-four')]
import score
from calculate import compute
from calculation_proof import contains_number, published_date, verify_formula
from compact_pointer import events, operator
from focus_grounding import choose_grounded, stems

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


ARG = r'(?:\d{4}-\d{2}-\d{2}|@\d{1,2})'
CALENDAR = re.compile(rf'(?:diff|days|months|years)\(\s*({ARG})\s*,\s*({ARG})\s*\)')
INTERVAL = re.compile(r'прош|отдел|между|(?:от|с) .+ до |промежут|интервал|спустя|через',re.I)


def repair(record, packet):
    if record['result'] is not None:
        return record, True, False
    unit = operator(packet['unit'])
    if not unit or not INTERVAL.search(packet['question']):
        return record, False, False
    post_dates = [row['date'] for row in packet['posts']]
    for line in reversed(record['text'].splitlines()):
        expr, pipe, citation = line.strip().strip('`').partition('|')
        if not pipe:
            continue
        expr = expr.strip()
        if expr.startswith('diff(') and expr.endswith('))'):
            expr = expr[5:-1].strip()
        match = CALENDAR.fullmatch(expr)
        if not match:
            continue
        a,b = match.groups()

        def resolve(arg):
            if arg.startswith('@'):
                idx = int(arg[1:])
                if not 1<=idx<=len(post_dates):
                    raise ValueError('Missing source index')
                return date.fromisoformat(post_dates[idx-1])
            return date.fromisoformat(arg)

        try:
            ordered = sorted((a,b),key=resolve)
            formula = f'{unit}({ordered[0]},{ordered[1]})'
            answer, valid = compute(formula,post_dates)
        except ValueError:
            continue
        chosen = [int(x)-1 for x in re.findall(r'(?<!\d)\d{1,2}(?!\d)',citation)
                  if 1<=int(x)<=len(post_dates)]
        sources = list(dict.fromkeys(chosen))[:5]
        citations = [str(packet['posts'][i]['id']) for i in sources]
        raw = {**record,'text':formula+' | '+citation,'result':[answer,' '.join(citations),valid]}
        strict = True
        for arg, phrase in zip(ordered,events(packet['question'])):
            if not any(published_date(arg,packet,{packet['posts'][i]['id']:packet['posts'][i]}) and
                       stems(phrase)&stems(packet['posts'][i]['text']) for i in sources):
                strict = False
        return raw,strict,True
    return record,False,False


def run():
    old = table(root/'numeric-archive-oof.csv')
    groups = table(data/'train_groups.csv').group
    posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    gold = {item['id']:item for item in score.load_gold([str(data/'train.csv')])}
    archive = json.loads((root/'checks/numeric-choice-event-candidates.json').read_text())
    left,right = map(load,RUNS)
    order = [k for k in left if k in right]
    assert order and order == [k for k in right if k in left]
    methods = ('baseline','3.5_guarded','3.6_original','3.6_repaired','3.6_repaired_strict','agreement','oracle')
    totals = np.zeros(len(methods))
    by_story = defaultdict(lambda:np.zeros(len(methods)+1))
    weighted_count = 0.
    candidates = []
    new_correct = [0.,0.]
    repaired = eligible = 0
    for key in order:
        packet,a = left[key]
        b_packet,b = right[key]
        assert packet==b_packet
        previous = dict(answer=old.at[key,'answer'],evidence=old.at[key,'evidence'].split())
        item = gold[key]
        a_raw,a_pick,a_ok = guarded(packet,a,previous,posts)
        b_raw,b_pick,b_ok = guarded(packet,b,previous,posts)
        fixed,strict,changed = repair(b,packet)
        _,new_pick,new_ok = guarded(packet,fixed,previous,posts)
        repaired += int(changed)
        eligible += int(changed and new_ok and strict)
        final_pick = new_pick if strict else b_pick
        if a_ok and b_ok and same(a_pick['answer'],b_pick['answer']) and same(b_pick['answer'],a_pick['answer']):
            citations = list(dict.fromkeys([*a_raw['evidence'],*b_raw['evidence'],*previous['evidence']]))[:5]
            agreement = dict(answer=a_pick['answer'],evidence=citations)
        else:
            agreement = previous
        options = [previous,a_pick,b_pick,new_pick,final_pick,agreement]
        values = [score.score_item(item,r)['s'] for r in options]
        values.append(max(values))
        w = item['_w']
        weighted_count += w
        totals += w*np.asarray(values)
        by_story[groups.at[key]] += w*np.r_[1.,np.asarray(values)-values[0]]
        old_options = [o['answer'] for o in archive.get(key,[])]+[previous['answer']]
        for k,(trusted,ok,record) in enumerate(((a_pick,a_ok,a),(final_pick,new_ok and strict,fixed))):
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
                  available=[len(left),len(right)],repair_decoded=repaired,repair_guarded_and_role_checked=eligible)
    print(result,flush=True)
    (out/'teacher-calendar-metrics.json').write_text(json.dumps(result,indent=2))
    (out/'teacher-calendar-novel.json').write_text(json.dumps(candidates,ensure_ascii=False))


run()
