def numeric_gap_audit():
    from collections import Counter, defaultdict
    import json
    from pathlib import Path
    import re
    import sys
    import pandas as pd

    inputs = Path('/kaggle/input')
    root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
    data = next(inputs.rglob('qwen-nf4')).parent / 'data'
    sys.path[:0] = [str(root), str(data)]
    import score
    from calculation_proof import contains_number, published_date
    from focus_grounding import proof_score

    def table(path):
        return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')

    def load(path):
        return json.loads(path.read_text())

    train = table(data / 'train.csv')
    old = table(root / 'numeric-archive-oof.csv')
    frontier = table(next(inputs.rglob('archive-frontier.csv')))
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['post_id','date','text']).set_index('post_id')
    extra = load(root / 'checks/numeric-choice-event-candidates.json')
    programs = load(root / 'program-targets-train.json')
    pools = [load(root / 'checks' / f'{name}-search-lists.json') for name in ('planned','passage')]
    buckets = defaultdict(Counter)
    bullet = re.compile(r'^\s*(?:[-•▪●]|\d{1,2}[).])\s+\S')
    for item in score.load_gold([str(data / 'train.csv')]):
        qid = item['id']
        if item['answer_format'] != 'number':
            continue
        row = train.loc[qid]
        refs = old.at[qid,'evidence'].split()
        pred = dict(answer=old.at[qid,'answer'],evidence=refs)
        truth,valid = score.norm(item['answer'],'number')
        weight = item['_w']
        keys = ('all_numbers',row.level)
        for key in keys:
            buckets[key]['total_weight'] += weight
        if not valid or not isinstance(truth,float):
            continue
        if score.correct(score.norm(pred['answer'],'number')[0],truth,'number'):
            continue
        if frontier.at[qid,'answer_possible'].lower() == 'true':
            continue
        extended = any(score.correct(score.norm(o['answer'],'number')[0],truth,'number')
                       for o in extra.get(qid,[]))
        selected = set(map(int,refs))
        for pool in pools:
            selected.update(pool[qid]['rank'][:24])
        bundle = {p:dict(id=p,date=str(posts.at[p,'date']),text=posts.at[p,'text']) for p in item['_G']}
        assert all(v['date']<=row.asked_at for v in bundle.values())
        packet = dict(format='number',unit=row.unit,question=row.question,date=row.asked_at)
        def support(docs):
            literal = any(contains_number(item['answer'],row.unit,{p:v})
                          and proof_score(item['answer'],packet,[v])>=.55 for p,v in docs.items())
            if literal:
                return 'literal'
            for prog in programs.get(qid,[]):
                ids,args = prog['posts'],prog['args']
                if not ids or not set(ids)<=set(docs) or len(args)!=2:
                    continue
                calendar = prog['op'] in ('days','months','years')
                if len(ids)!=2 and not (len(ids)==1 and calendar and args[1]==row.asked_at):
                    continue
                check = (lambda a,p:published_date(a,{}, {p:docs[p]})) if calendar else (lambda a,p:contains_number(a,row.unit,{p:docs[p]}))
                if all(check(a,p) for a,p in zip(args,ids)):
                    return 'calendar' if calendar else 'arithmetic'
            if 2 <= truth <= 24 and truth.is_integer():
                for v in docs.values():
                    runs = re.split(r'\n\s*\n',v['text'])
                    if any(sum(bool(bullet.match(line)) for line in para.splitlines())==int(truth) for para in runs):
                        return 'list_length_weak'
            return 'unexplained'

        top = support({p:v for p,v in bundle.items() if p in selected})
        any_doc = support(bundle)
        if extended:
            cause = 'already_in_extended_candidates'
        elif top!='unexplained':
            cause = 'retrieved_'+top
        elif any_doc!='unexplained':
            cause = 'only_in_gold_'+any_doc
        else:
            cause = 'unexplained'
        before = score.score_item(item,pred)['s']
        after = score.score_item(item,dict(answer=item['answer'],evidence=refs))['s']
        for key in keys:
            counts = buckets[key]
            counts['missing_rows'] += 1
            counts['missing_weight'] += weight
            counts[cause+'_rows'] += 1
            counts[cause+'_recoverable_score_mass'] += weight*(after-before)
    results = {}
    for key, counts in buckets.items():
        total = counts['total_weight']
        results[key] = {k.replace('_recoverable_score_mass','_points'):100*v/total
                        if k.endswith('_recoverable_score_mass') else v for k,v in counts.items()}
    path = Path('/kaggle/working/numeric-gap-diagnostic.json')
    path.write_text(json.dumps(results,indent=2))
    print('Numeric gap audit complete',flush=True)

numeric_gap_audit()
