"""Test which published evidence fits in each Qwen context budget."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent/'data'
helper = next(inputs.rglob('cpu_moe.py')).parent
sys.path[:0] = [str(root),str(data),str(helper),str(root/'kaggle/program-four')]
import score
from cpu_moe import prompt
from calculation_proof import contains_number, published_date
from compact_pointer import events, operator
from focus_grounding import stems

CUT = re.compile(r'(?<=[.!?])\s+|\n+')
ANCHORS = re.compile(r'\b(?:\d[\d.,:–-]*|январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|сегодня|вчера|завтра)\b',re.I)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def load(path):
    return json.loads(path.read_text())


def original_excerpt(text, question):
    if len(text) <= 460:
        return text
    relevant = stems(question)
    lines = CUT.split(text)
    top = sorted(lines, key=lambda s: len(stems(s)&relevant)/(1+len(s)/300), reverse=True)[:3]
    return ' '.join(dict.fromkeys([lines[0][:95], *[line[:125] for line in top]])).strip()


def support_numeric(row, bundle, item, programs):
    annotated = {p:a for p,a in bundle.items() if p in item['_G']}
    target = item['answer']
    if row.answer_format == 'date':
        if target in score.SPECIAL:
            return False
        return published_date(target,{},annotated)
    if target in score.SPECIAL:
        return False
    if contains_number(target,row.unit,annotated):
        return True
    for program in programs:
        args,pids = program['args'],program['posts']
        if not set(pids) <= set(annotated):
            continue
        if program['op'] in ('days','months','years'):
            if all(published_date(arg,{}, {p:annotated[p]}) for arg,p in zip(args,pids)):
                return True
        elif all(contains_number(arg,row.unit,{p:annotated[p]}) for arg,p in zip(args,pids)):
            return True
    return False


def score_window(row, candidate):
    terms = stems(candidate)
    q = stems(row.question)
    focus = [stems(phrase) for phrase in events(row.question)]
    rarity = len(terms&stems(row.unit))
    match = len(terms&q)/max(1,len(q))
    edge = max(len(terms&f)/max(1,len(f)) for f in focus)
    mentioned = bool(ANCHORS.search(candidate))
    return match + .30*edge + (.065+.04*rarity)*mentioned


def clip(row, text, cap, tokenizer, covered=''):
    if cap<2:
        return ''
    if len(tokenizer.encode(text,add_special_tokens=False))<=cap:
        return text
    candidates = []
    seen = stems(covered)
    doc = CUT.split(text)
    for sentence in doc[:32]:
        if not sentence.strip():
            continue
        potential = [sentence]
        for anchor in list(ANCHORS.finditer(sentence))[:12]:
            size = max(28,min(180,int(cap*3.1)))
            left = max(0,anchor.start()-size//2)
            right=min(len(sentence),left+size)
            if left and sentence[left-1].isalnum() and sentence[left].isalnum():
                gap = re.search(r'\s',sentence[left:right])
                if gap:
                    left += gap.end()
            if right<len(sentence) and sentence[right-1].isalnum() and sentence[right].isalnum():
                boundary = sentence.rfind(' ',left,right)
                if boundary>anchor.end():
                    right=boundary
            potential.append(sentence[left:right])
        for snippet in dict.fromkeys(potential):
            tokens = tokenizer.encode(snippet,add_special_tokens=False)
            if len(tokens)>cap:
                snippet = tokenizer.decode(tokens[:cap],skip_special_tokens=True).strip()
            if snippet and snippet not in covered:
                terms = stems(snippet)
                novelty = len(terms-seen)/max(1,len(terms))
                candidates.append((score_window(row,snippet)+.14*novelty*bool(covered),snippet))
    return max(candidates,default=(0.,''))[1]


def doc_tokens(docs, tokenizer):
    text='\n'.join(f'[{i}] {row["date"]}. {row["text"]}' for i,row in enumerate(docs,1))
    return len(tokenizer.encode(text,add_special_tokens=False))


def prompt_tokens(row, docs, tokenizer):
    packet = dict(question=row.question,date=row.asked_at,format=row.answer_format,unit=row.unit,posts=docs)
    context = tokenizer.apply_chat_template(prompt(packet,True),tokenize=False,
                                             enable_thinking=False,add_generation_prompt=True)
    return len(tokenizer.encode(context,add_special_tokens=False))


def allocate(row, options, budget, full_budget, tokenizer):
    raw = doc_tokens([{**p,'text':''} for p in options],tokenizer)
    left = max(0,budget-raw-1)
    if left < 6*len(options):
        return None
    mass = 1/(2+np.arange(len(options)))**.39
    caps = np.floor(left*mass/mass.sum()).astype(int)
    updated = [{**p,'text':clip(row,p['text'],cap,tokenizer)} for p,cap in zip(options,caps)]
    while prompt_tokens(row,updated,tokenizer)>full_budget:
        k=max(range(len(updated)),key=lambda i:len(updated[i]['text']))
        current=tokenizer.encode(updated[k]['text'],add_special_tokens=False)
        if len(current)<2:
            return None
        updated[k]['text']=tokenizer.decode(current[:-1],skip_special_tokens=True).strip()
    return updated


def extend(row, baseline, tail, full_budget, tokenizer):
    """Keep the original excerpts and use only the remaining space for new ones."""
    free = full_budget - prompt_tokens(row,baseline,tokenizer)
    while tail:
        remaining = free - doc_tokens([{**p,'text':''} for p in tail],tokenizer)
        if remaining >= 24*len(tail):
            break
        tail = tail[:-1]
    if not tail:
        return baseline
    caps = np.floor(remaining / len(tail) * np.linspace(1.2,.8,len(tail))).astype(int)
    result = list(baseline)
    for post,cap in zip(tail,caps):
        excerpt = clip(row,post['text'],int(cap),tokenizer)
        extended = [*result,{**post,'text':excerpt}]
        if excerpt and prompt_tokens(row,extended,tokenizer) <= full_budget:
            result = extended
    return result


def recover_excerpts(row, baseline, full, full_budget, tokenizer):
    """Use the larger context to show fuller text from the same publications."""
    remaining = full_budget - prompt_tokens(row,baseline,tokenizer)
    result = list(baseline)
    for j,post in enumerate(baseline):
        text = full[post['id']]['text']
        if not remaining or len(post['text']) >= len(text):
            continue
        old_count = len(tokenizer.encode(post['text'],add_special_tokens=False))
        use = min(remaining,max(24,remaining//(len(baseline)-j)))
        # An untouched full publication contains every original sentence. Until
        # it fits, keep the old excerpt alongside a new excerpt of the same post.
        if len(tokenizer.encode(text,add_special_tokens=False)) > old_count+use:
            longer = clip(row,text,use,tokenizer,covered=post['text'])
            text = post['text'] if not longer or longer in post['text'] else f"{post['text']} … {longer}"
        extended = [*result[:j],{**post,'text':text},*result[j+1:]]
        size = prompt_tokens(row,extended,tokenizer)
        if size <= full_budget:
            result = extended
            remaining = full_budget-size
    return result


def run(expand):
    train, test = (read(data/f'{part}.csv') for part in ('train','test'))
    q = pd.concat([train,test])
    base = pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    labels = {item['id']:item for item in score.load_gold([str(data/'train.csv')])}
    groups = read(data/'train_groups.csv').group
    posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    paths = [load(root/'checks'/f'{name}-search-lists.json') for name in ('planned','passage')]
    hops = load(next(inputs.rglob('two-hop-source-lists.json')))
    candidates = load(root/'checks/numeric-choice-event-candidates.json')
    known = load(root/'program-targets-train.json')
    pivot = load(next(inputs.rglob('context-proof-packets.json')))
    ids = {x['qid'] for x in pivot}
    weights = next(p.parent for p in inputs.rglob('tokenizer_config.json') if p.parent.name=='Qwen3.5-4B')
    tokenizer = AutoTokenizer.from_pretrained(weights,local_files_only=True)
    names = ('old','tail_150','tail_200','longer_200') if expand else ('old','18','24','30')
    summaries = defaultdict(lambda:np.zeros(len(names)+1))
    totals = defaultdict(lambda:defaultdict(lambda:np.zeros(len(names))))
    packets = {}
    sizes = []
    for row in q.itertuples():
        if row.answer_format not in ('number','date') or row.Index not in labels:
            continue
        qid = row.Index
        old = list(map(int,base.at[qid,'evidence'].split()))
        rrf = Counter()
        for bank,w in ((old,1.8),(paths[0][qid]['rank'][:12],1.),(paths[1][qid]['rank'][:12],1.1),(hops[qid]['rank'][:10],.65)):
            for k,p in enumerate(bank):
                rrf[p]+=w/(3+k)
        first = sorted(rrf,key=rrf.get,reverse=True)[:12]
        for j,c in enumerate(candidates.get(qid,[])[:18]):
            for p in dict.fromkeys([*c.get('pair',[]),*c['evidence'][:2]]):
                rrf[p]+=.22/(j+3)
        tail = [p for p in sorted(rrf,key=rrf.get,reverse=True) if p not in first]
        expanded = first+tail
        full = {p:dict(id=p,date=str(posts.at[p,'date']),text=posts.at[p,'text']) for p in expanded}
        assert all(p['date']<=row.asked_at for p in full.values())
        baseline = [{**full[p],'text':original_excerpt(full[p]['text'],row.question)} for p in first]
        budget = doc_tokens(baseline,tokenizer)
        full_budget = prompt_tokens(row,baseline,tokenizer)
        variants = [baseline]
        if expand:
            middle = max(full_budget,min(3450,int(full_budget*1.50)))
            limit = max(full_budget,min(3450,full_budget*2))
            variants.extend([
                extend(row,baseline,[full[p] for p in tail[:8]],middle,tokenizer),
                extend(row,baseline,[full[p] for p in tail[:16]],limit,tokenizer),
                recover_excerpts(row,baseline,full,limit,tokenizer),
            ])
            caps = [full_budget,middle,limit,limit]
            sizes.append([(len(docs),prompt_tokens(row,docs,tokenizer)) for docs in variants])
            assert all(n<=cap for (_,n),cap in zip(sizes[-1],caps))
        else:
            for size in (18,24,30):
                proposal = allocate(row,[full[p] for p in expanded[:size]],budget,full_budget,tokenizer) or baseline
                assert prompt_tokens(row,proposal,tokenizer)<=full_budget
                variants.append(proposal)
        if qid in ids:
            packet = dict(qid=qid,question=row.question,date=row.asked_at,format=row.answer_format,unit=row.unit)
            packets[qid] = {**packet,'views':dict(zip(names,variants))} if expand else {**packet,'posts':variants[2]}
        item = labels[qid]
        if item['answer'] in score.SPECIAL:
            continue
        ok = [support_numeric(row,{p['id']:p for p in docs},item,known.get(qid,[])) for docs in variants]
        for key in (row.answer_format,f'{row.answer_format}:{row.level}',*(['35b-pilot'] if qid in ids else [])):
            w = item['_w']
            summaries[key] += w*np.array([1.,*ok])
            totals[key][groups.at[qid]] += w*np.r_[1.,np.asarray(ok[1:],dtype=float)-float(ok[0])]
    metrics = {k:{name:float(v) for name,v in zip(names,x[1:]/x[0])} for k,x in summaries.items()}
    for k, item in totals.items():
        blocks = np.array(list(item.values()))
        draws = np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))
        bootstrap = blocks[draws].sum(1)
        metrics[k]['delta_ci'] = np.quantile(bootstrap[:,1:]/bootstrap[:,:1],[.025,.975],axis=0).T.tolist()
    stage = 'larger-context' if expand else 'token-budget'
    if expand:
        values = np.asarray(sizes)
        metrics['inputs'] = {name:dict(mean_documents=float(values[:,i,0].mean()),
                                       mean_tokens=float(values[:,i,1].mean()),
                                       max_tokens=int(values[:,i,1].max())) for i,name in enumerate(names)}
    print(metrics,flush=True)
    (out/f'{stage}-metrics.json').write_text(json.dumps(metrics,indent=2))
    assert set(packets)==ids
    (out/f'{stage}-packets.json').write_text(json.dumps([packets[x['qid']] for x in pivot],ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--expand',action='store_true')
    args = parser.parse_args()
    with threadpool_limits(3):
        run(args.expand)
