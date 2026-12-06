"""Measure grouped transfer of generated operand questions on dated official sources."""
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from generate import calculate,extract,generate,multiplier,pairs,terms

def op_for(q,unit):
    if re.search('во сколько раз|отношени',q):return 'ratio'
    if re.search('процент|%',q+' '+unit) and re.search('измен|вырос|рост|увелич|сниз',q):return 'increase'
    if re.search('вычесть|вычитан|минус|превышает|превысил',q):return 'signed_diff'
    if re.search('насколько|на сколько|разниц|разность|больше|меньше|дороже|дешевле',q):return 'abs_diff'
    if re.search('в сумме|всего|суммар|вместе|сложить|оба|обе',q):return 'sum'

def feature(question,a,b,rank,preferred):
    qa=terms(question)
    aa,bb=terms(a.role),terms(b.role)
    def hit(x):return len(x&qa)/max(1,len(x))
    return [hit(aa),hit(bb),min(hit(aa),hit(bb)),max(hit(aa),hit(bb)),
            len(qa&(aa|bb))/max(1,len(qa)),len(aa&bb)/max(1,len(aa|bb)),
            a.post_id==b.post_id,1/(1+rank[a.post_id]),1/(1+rank[b.post_id]),
            a.post_id in preferred,b.post_id in preferred,float(a.date==b.date)]

def choices(question,unit,op,ids,preferred,posts,asked):
    if not op:return []
    rank={p:i for i,p in enumerate(ids)}
    facts=[]
    query=terms(question)
    for p in ids:
        post=posts.loc[p]
        assert str(post.date)<=asked
        f=extract(dict(id=p,date=str(post.date),text=post.text),asked)
        facts.extend(sorted(f,key=lambda v:-len(terms(v.role)&query))[:10])
    output=[]
    for a,b in pairs(facts):
        if op in ('sum','abs_diff','signed_diff') and unit:
            from generate import MEASURES
            matches=[k for k,pat in MEASURES.items() if re.search(pat,unit,re.I)]
            if matches and a.dimension not in matches:continue
        for left,right in ([(a,b),(b,a)] if op in ('ratio','signed_diff') else [(a,b)]):
            value=calculate(op,left,right)
            if value is None:continue
            if op in ('sum','abs_diff','signed_diff'):value/=multiplier(unit)
            x=feature(question,left,right,rank,preferred)
            output.append((op,left,right,float(value),x))
    return sorted(output,key=lambda t:-(t[4][4]+.2*(t[4][7]+t[4][8])))[:150]

def same_formula(c,targets,unit,*,compiled=False):
    """Match both the operation and its two (post, value) arguments."""
    op,a,b,_,_=c
    factor=multiplier(unit) if op in ('sum','abs_diff','signed_diff') else Decimal(1)
    pair=[(a.post_id,Decimal(a.value)/factor),(b.post_id,Decimal(b.value)/factor)]
    if op=='abs_diff' and compiled:
        # abs(A-B) can be emitted as max(A,B)-min(A,B) for these specific values.
        pair.sort(key=lambda operand:-operand[1])
        op='signed_diff'
    for t in targets:
        target_op={'diff':'signed_diff'}.get(t['op'],t['op'])
        if target_op!=op or len(t['posts'])!=2 or len(t['args'])!=2:continue
        gold=[(int(p),Decimal(str(v))) for p,v in zip(t['posts'],t['args'])]
        if pair==gold or (op in ('abs_diff','sum') and pair[::-1]==gold):return True
    return False

def check_operations():
    from generate import Operand
    left=Operand(1,'2025-01-01',0,1,'4','руб','4 руб.','4 руб.','первая цена')
    right=Operand(2,'2025-01-02',0,1,'10','руб','10 руб.','10 руб.','вторая цена')
    assert calculate('signed_diff',left,right)==-6 and calculate('abs_diff',left,right)==6
    assert calculate('ratio',left,right)==Decimal('.4') and calculate('ratio',right,left)==Decimal('2.5')
    assert calculate('increase',left,right)==150 and calculate('increase',right,left)==-60
    target=[dict(op='diff',posts=[2,1],args=['10','4'])]
    assert not same_formula(('signed_diff',left,right,-6,[]),target,'руб')
    assert same_formula(('signed_diff',right,left,6,[]),target,'руб')
    assert not same_formula(('abs_diff',left,right,6,[]),target,'руб')
    assert same_formula(('abs_diff',left,right,6,[]),target,'руб',compiled=True)
    for op in ('increase','ratio'):
        target=[dict(op=op,posts=[1,2],args=['4','10'])]
        assert same_formula((op,left,right,0,[]),target,'')
        assert not same_formula((op,right,left,0,[]),target,'')
    return True

def run():
    check_operations()
    inp=Path('/kaggle/input')
    data=next(inp.rglob('qwen-nf4')).parent/'data'
    root=next(inp.rglob('specialists-input.json')).parent/'reference/2b/overnight'
    aux=next(inp.rglob('factorized-input.json')).parent
    sys.path[:0]=[str(root),str(data),str(aux)]
    import score
    from split_by_ids import reader_folds
    rd=lambda p:pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
    train=rd(data/'train.csv');groups=rd(data/'train_groups.csv').loc[train.index,'group']
    folds=reader_folds(train,groups,aux/'kaggle/four-output')
    old=rd(next(inp.rglob('yesno-routed-merged-oof.csv')))
    posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    banks=[json.loads((root/'checks'/f'{s}-search-lists.json').read_text()) for s in ('planned','passage')]
    targets=json.loads((root/'program-targets-train.json').read_text())
    gold={s['id']:s for s in score.load_gold([str(data/'train.csv')])}
    examples_path=next(inp.rglob('examples_gold.jsonl'),None)
    examples={s['id']:s['type'] for s in (json.loads(l) for l in examples_path.read_text().splitlines() if l.strip())} if examples_path else json.loads(Path(__file__).with_name('example_types.json').read_text())
    assert examples and set(examples)<=set(train.index)
    rec={};syn={};coverage=defaultdict(Counter);synthetic_counts=Counter()
    for k,r in train[train.answer_format=='number'].iterrows():
        item=gold[k];op=op_for(r.question.lower(),r.unit)
        gids=list(dict.fromkeys(int(p) for p in item['_G'] if str(posts.at[p,'date'])<=r.asked_at))
        initial=list(map(int,old.at[k,'evidence'].split()))
        ids=list(dict.fromkeys([*initial,*(p for z in zip(*[b[k]['rank'][:8] for b in banks]) for p in z)]))[:14]
        def ok(v):return score.correct(v,score.norm(item['answer'],'number')[0],'number')
        rows=choices(r.question,r.unit,op,ids,initial,posts,r.asked_at)
        annot=choices(r.question,r.unit,op,gids,gids,posts,r.asked_at)
        labels=[ok(t[3]) and bool(set([t[1].post_id,t[2].post_id])&set(gids)) for t in rows]
        rec[k]=(rows,labels)
        reproduced=Counter()
        typed={p:extract(dict(id=p,date=str(posts.at[p,'date']),text=posts.at[p,'text']),r.asked_at) for p in gids}
        for target in targets.get(k,[]):
            expected_op={'diff':'signed_diff','sum':'sum','ratio':'ratio','increase':'increase'}.get(target['op'])
            if expected_op is None or len(target['posts'])!=2 or len(target['args'])!=2:continue
            reproduced['programs']+=1
            scale=multiplier(r.unit) if expected_op in ('sum','signed_diff') else Decimal(1)
            sides=[[f for f in typed.get(int(pid),[]) if Decimal(f.value)==Decimal(str(arg))*scale]
                   for pid,arg in zip(target['posts'],target['args'])]
            aligned=False
            emitted=False
            for left in sides[0]:
                for right in sides[1]:
                    if left==right or left.dimension!=right.dimension:continue
                    aligned=True
                    generated=generate(expected_op,left,right,r.asked_at)
                    if generated and ok(float(Decimal(generated['answer'])/scale)):emitted=True
            reproduced['programs_typed_at_given_sources']+=aligned
            reproduced['programs_question_and_value_reproduced']+=emitted
        for tag in [r.level,'all',*(['example:'+examples[k]] if k in examples else [])]:
            x=coverage[tag];x.update(reproduced);x['questions']+=1;x['operation_recognized']+=bool(op)
            x['checked_arithmetic_target']+=any(t['op'] in ('sum','diff','ratio','increase') for t in targets.get(k,[]))
            for n,ls in [('gold_posts',annot),('retrieval',rows)]:
                x[n+'_value']+=any(ok(v[3]) for v in ls)
                x[n+'_formula']+=any(same_formula(v,targets.get(k,[]),r.unit) for v in ls)
                x[n+'_compiled_formula']+=any(same_formula(v,targets.get(k,[]),r.unit,compiled=True) for v in ls)
        facts=[f for p in gids[:5] for f in extract(dict(id=p,date=str(posts.at[p,'date']),text=posts.at[p,'text']),r.asked_at)[:8]]
        synthetic=[]
        possible=list(pairs(facts))
        for j,op2 in enumerate(('sum','abs_diff','signed_diff','ratio','increase')):
            # Vary source roles; a percentage change needs two dates.
            trials=sorted(possible,key=lambda ab:(ab[0].post_id==ab[1].post_id if j%2 else ab[0].post_id!=ab[1].post_id,
                                                   -len(terms(ab[0].role)&terms(ab[1].role)),ab[0].start,ab[1].start))
            for a,b in trials:
                gen=generate(op2,a,b,r.asked_at)
                if gen:break
            else:continue
            candidates=choices(gen['question'],gen['unit'],op2,gids[:5],gids[:5],posts,r.asked_at)
            positive=[v for v in candidates if v[1]==a and v[2]==b]
            negative=[v for v in candidates if (v[1],v[2])!=(a,b) and not(op2 in ('sum','abs_diff') and (v[2],v[1])==(a,b))]
            if positive and negative:
                synthetic.extend([(positive[0][4],1),*[(v[4],0) for v in negative[:4]]])
                synthetic_counts[op2]+=1
                synthetic_counts['two_posts' if a.post_id!=b.post_id else 'one_post']+=1
        syn[k]=synthetic
    metrics={}; results=Path('/kaggle/working')
    for augment in (False,True):
        pred=old.copy();stat=Counter()
        for fit,held in folds:
            xx=[];yy=[];ww=[]
            for k in train.index[fit]:
                if k not in rec:continue
                rows,lab=rec[k]
                pos=[j for j,y in enumerate(lab) if y];neg=[j for j,y in enumerate(lab) if not y][:8]
                if pos:
                    for j in [*pos[:3],*neg]:
                        xx.append(rows[j][4]);yy.append(int(lab[j]));ww.append(1.)
                if augment:
                    for x,y in syn[k]:xx.append(x);yy.append(y);ww.append(.35)
            if len(set(yy))<2:continue
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,random_state=42,max_iter=300))
            model.fit(xx,yy,logisticregression__sample_weight=ww)
            for k in train.index[held]:
                if k not in rec:continue
                rows,lab=rec[k]
                if not rows:continue
                prob=model.predict_proba([t[4] for t in rows])[:,1];j=int(prob.argmax())
                c=rows[j];stat['ranked']+=1;stat['top_value']+=score.correct(c[3],score.norm(gold[k]['answer'],'number')[0],'number')
                stat['top_formula']+=same_formula(c,targets.get(k,[]),train.at[k,'unit'])
                stat['top_compiled_formula']+=same_formula(c,targets.get(k,[]),train.at[k,'unit'],compiled=True)
                if prob[j] < .8:continue
                stat['overrides']+=1
                ids=list(dict.fromkeys([str(c[1].post_id),str(c[2].post_id),*old.at[k,'evidence'].split()]))[:5]
                pred.loc[k]=format(c[3],'.12g'),' '.join(ids)
        name='synthetic' if augment else 'real'
        path=results/f'arithmetic-{name}-oof.csv';pred.loc[train.index].to_csv(path)
        stat['CV']=score.run(str(path),[str(data/'train.csv')])[1]['S']
        metrics[name]=stat
    metrics['synthetic_counts']=synthetic_counts;metrics['operation_checks_passed']=True;metrics['coverage']=dict(coverage);metrics['synthetic_pairs']=sum(sum(y for _,y in v) for v in syn.values())
    (results/'arithmetic-generator-metrics.json').write_text(json.dumps(metrics,indent=2))
    print(metrics,flush=True)
if __name__=='__main__':run()
