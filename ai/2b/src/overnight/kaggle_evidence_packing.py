"""Choose a dozen publications that preserve distinct evidence for a calculation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent/'data'
archive = next(inputs.rglob('portable-evaluation.json')).parent/'reference/2b'
sys.path[:0] = [str(root),str(data)]
import score
from calculation_proof import contains_number, published_date
from compact_pointer import events, operator
from focus_grounding import stems


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')


def load(path):
    return json.loads(path.read_text())


def select(ids, vectors, qpos, row, rrf, proofs, posts, variant):
    positions = posts.index.get_indexer(ids)
    assert (positions >= 0).all()
    v = vectors[qpos + positions]
    similarity = v@v.T
    prior = np.array([rrf.get(p,0.) for p in ids])
    prior /= max(prior.max(initial=0.),.1)
    chosen = [p for p in range(min(4,len(ids)))]
    roles = [stems(phrase) for phrase in events(row.question)]
    is_interval = operator(row.unit) is not None and roles[0]!=roles[1]
    memberships = []
    pairing = Counter()
    agreement = Counter()
    if is_interval and variant == 'complementary':
        for rank, option in enumerate(proofs):
            a = option.get('pair')
            if not a or a[0]==a[1]:
                continue
            for p,s in (a, reversed(a)):
                pairing[(p,s)] += 1/(rank+3)
                agreement[p] += 1/(rank+3)
    for p in ids:
        spans = stems(posts.at[p,'text'])
        memberships.append([len(spans&role)/max(1,len(role)) for role in roles])
    roles_by_doc = np.array(memberships)
    scale = np.maximum(roles_by_doc.max(0,initial=0),.4)
    roles_by_doc /= scale
    dates = posts.loc[ids,'date'].astype(str).to_numpy()
    route = np.array([np.sqrt(agreement[p]) for p in ids])
    for _ in range(len(chosen),min(12,len(ids))):
        best_other = similarity[:,chosen].max(1)
        near_duplicate = np.maximum(0,(best_other-.79)/.21)
        repeated_day = np.sum(dates[:,None]==dates[np.array(chosen)][None,:],axis=1)
        novelty = -.25*near_duplicate-.045*repeated_day
        merit = prior+novelty
        if variant=='complementary' and is_interval:
            covered = roles_by_doc[chosen].sum(0)
            balanced = roles_by_doc@(1/(1+covered))
            linked = np.asarray([min(1.,sum(pairing[(p,ids[j])] for j in chosen)) for p in ids])
            merit += .14*balanced+.085*route+.14*linked
        merit[chosen] = -np.inf
        chosen.append(int(merit.argmax()))
    return [ids[i] for i in chosen]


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


def run():
    train, test = (read(data/f'{part}.csv') for part in ('train','test'))
    q = pd.concat([train,test])
    base = pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    gold = {item['id']:item for item in score.load_gold([str(data/'train.csv')])}
    groups = read(data/'train_groups.csv').group
    posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    vectors = np.load(archive/'e5-vectors.npy',mmap_mode='r')
    assert len(vectors)==len(q)+len(posts)
    sources = [load(root/'checks'/f'{name}-search-lists.json') for name in ('planned','passage')]
    hops = load(next(inputs.rglob('two-hop-source-lists.json')))
    numerical = load(root/'checks/numeric-choice-event-candidates.json')
    targets = load(root/'program-targets-train.json')
    names = ('old','diverse','complementary','all_retrieved')
    summary = defaultdict(lambda:np.zeros(len(names)+1))
    stories = defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    routes = {}
    for row in q.itertuples():
        if row.answer_format not in ('number','date'):
            continue
        qid = row.Index
        old = list(map(int,base.at[qid,'evidence'].split()))
        votes = Counter()
        for bank,w in ((old,1.8),(sources[0][qid]['rank'][:12],1.),(sources[1][qid]['rank'][:12],1.1),(hops[qid]['rank'][:10],.65)):
            for k,p in enumerate(bank):
                votes[p] += w/(3+k)
        earlier = sorted(votes,key=votes.get,reverse=True)
        opts = numerical.get(qid,[])
        for k, option in enumerate(opts[:18]):
            for p in dict.fromkeys([*option.get('pair',[]),*option['evidence'][:2]]):
                votes[p] += .22/(3+k)
        pool = list(dict.fromkeys([*earlier[:4],*sorted(votes,key=votes.get,reverse=True)]))
        assert all(str(posts.at[p,'date'])<=row.asked_at for p in pool)
        picked = (earlier[:12],*(select(pool,vectors,len(q),row,votes,opts,posts,name) for name in ('diverse','complementary')),pool)
        routes[qid] = {n:list(map(int,v)) for n,v in zip(names[:3],picked[:3])}
        item = gold.get(qid)
        if not item or item['answer'] in score.SPECIAL:
            continue
        date_proof = {p:dict(id=p,date=str(posts.at[p,'date']),text=posts.at[p,'text']) for p in pool if p in item['_G']}
        ok = [support_numeric(row,{p:date_proof[p] for p in selected if p in date_proof},item,targets.get(qid,[])) for selected in picked]
        key = f'{row.answer_format}:{row.level}'
        for level in (row.answer_format,key):
            summary[level] += item['_w']*np.array([1.,*ok])
            stories[level][groups.at[qid]] += item['_w']*np.array([1.,float(ok[2])-float(ok[0])])
    metrics = {k:{n:float(v) for n,v in zip(names,a[1:]/a[0])} for k,a in summary.items()}
    for k,outcomes in stories.items():
        blocks = np.array(list(outcomes.values()))
        boot = blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
        metrics[k]['complementary_delta_ci'] = np.quantile(boot[:,1]/boot[:,0],[.025,.975]).tolist()
    print(metrics,flush=True)
    (out/'evidence-packing-metrics.json').write_text(json.dumps(metrics,indent=2))
    (out/'evidence-packing-lists.json').write_text(json.dumps(routes))


with threadpool_limits(3):
    run()
