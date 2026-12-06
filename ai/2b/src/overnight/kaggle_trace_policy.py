"""Find pairs of quantities across retrieved reports, keeping evidence for each operand."""
from collections import Counter,defaultdict
import json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

inputs=Path('/kaggle/input');out=Path('/kaggle/working')
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from focus_grounding import stems,quantity_spans,unit_rules,proof_score
from calculation_proof import contains_number,published_date
from split_by_ids import reader_folds

def read(path):return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')
def load(path):return json.loads(path.read_text())
def equal(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')
def operators(q,unit):
    matches=[]
    if re.search('во сколько раз|отношени|сколько раз.*(?:больше|меньше)',q):matches.append('ratio')
    if re.search('прирост|изменил|вырос|снизил|увелич|рост',q) and ('%' in unit or 'процент' in q):matches.append('increase')
    if re.search('сумм|всего|вместе|слож|оба|обе|совокуп',q):matches.append('sum')
    if re.search('на сколько|насколько|разниц|вычест|больше|меньше|дороже|дешевле|сэконом',q):matches.append('diff')
    return matches
def operand_roles(q):
    parts=re.split(r',?\s+(?:чем|по сравнению с|относительно|против|вместо|и)\s+|\s*«[^»]+»\s*и\s*(?=«)',q,maxsplit=1)
    if len(parts)<2: return stems(q),stems(q)
    return stems(parts[0]),stems(parts[1])
def calculate(op,a,b):
    if op=='sum': return a+b
    if op=='diff':return abs(a-b)
    if min(a,b)<=0:return None
    r=max(a,b)/min(a,b)
    return r if op=='ratio' else 100*(r-1)
def frac(a,b):return len(a&b)/max(1,len(a))
def options(row,docs,ranks,base):
    ops=operators(row.question.lower(),row.unit)
    if not ops:return [],{},[]
    L,R=operand_roles(row.question.lower()); qt=stems(row.question);ut=stems(row.unit)
    desired=next((v for k,v in unit_rules.items() if k in row.unit.lower()),None)
    pool=[]
    for p in docs:
        d=posts.loc[p]; assert str(d.date)<=row.asked_at
        text=d.text.lower().replace('ё','е').replace('\xa0',' ')
        for v,lo,hi in dict.fromkeys(quantity_spans(text,row.unit)):
            if not np.isfinite(v) or v<0 or v>1e13:continue
            local=text[max(0,lo-90):hi+90]
            words=stems(local); tail=text[hi:hi+40]
            unit=bool(ut&stems(tail) or desired and re.search(desired,tail))
            left,right=frac(L,words),frac(R,words)
            noun=tuple(re.findall(r'[а-я]{3,}',tail)[:1])
            f=.7*frac(qt,words)+.3*ranks[p]+.55*unit
            pool.append((v,p,lo,noun,unit,left,right,f,hi))
    def best(k):
        res={}
        for m in sorted(pool,key=lambda t:t[7]+t[k],reverse=True):
            res.setdefault((m[0],m[1],m[3]),m)
            if len(res)==64:break
        return list(res.values())
    by_doc=defaultdict(list)
    for m in pool:
        by_doc[m[1]].append(m)
    result={}; oldset=set(map(int,base.evidence.split()))
    if 'diff' not in ops:return [],{},pool
    multiplicity=defaultdict(set)
    for pid,mentions in by_doc.items():
        text=posts.at[pid,'text'].lower().replace('ё','е').replace('\xa0',' ')
        for ai,a in enumerate(mentions):
            for b in mentions[ai+1:]:
                if a[2]>b[2]:a1,b1=b,a
                else:a1,b1=a,b
                if a1[8]>b1[2] or a1[0]==b1[0]:continue
                gap=b1[2]-a1[8]
                if gap>650:continue
                link=text[a1[8]:b1[2]]
                before=text[max(0,a1[2]-55):a1[2]]
                boundary=len(re.findall(r'[!?]|\.(?:\s|$)|\n',link))
                contrast=bool(re.search(r'вместо|против|тогда как|в сравнении|ранее|теперь|стало|составил|было|стали|больше|меньше|дороже|дешевле|раньше',link))
                interval=bool(re.search(r'(?:\bс|\bот)\s*$',before) and re.search(r'\bдо\b',link))
                same=bool(a1[3] and b1[3] and a1[3][0][:4]==b1[3][0][:4])
                v=abs(a1[0]-b1[0]);ans=format(v,'.10g')
                multiplicity[ans].add(pid)
                align=max(a1[5]+b1[6],a1[6]+b1[5])
                f=a1[7]+b1[7]+align+.6*contrast+.6*interval+.5*same+.38*(a1[4] and b1[4])+.33/(1+boundary)+.32*ranks[pid]
                if ans in result and result[ans][0]>=f:continue
                features=[f,ranks[pid],pid in oldset,gap/650,boundary,contrast,interval,same,a1[4],b1[4],align,
                          np.log1p(a1[0]),np.log1p(b1[0]),np.log1p(v),frac(qt,stems(link)),len(mentions)]
                result[ans]=(f,features,(pid,pid),'diff',(a1[0],b1[0]))
    for ans,trace in result.items():
        trace[1].append(len(multiplicity[ans]))
    return sorted(result,key=lambda n:-result[n][0]),result,pool
train,test=[read(data/f'{s}.csv') for s in ('train','test')];q=pd.concat([train,test])
base=pd.concat([read(next(inputs.rglob(f'yesno-routed-merged{s}.csv'))) for s in ('-oof','')]).loc[q.index]
posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
gold={v['id']:v for v in score.load_gold([str(data/'train.csv')])}
groups=read(data/'train_groups.csv').loc[train.index,'group']
banks=[load(root/'checks'/f'{name}-search-lists.json') for name in ('planned','passage')]
extended=load(root/'checks/numeric-choice-event-candidates.json')
frontier=read(next(inputs.rglob('archive-frontier.csv')))
prog=load(root/'program-targets-train.json')
diagnostics=defaultdict(Counter)
cases={};cuts=(1,3,10,40,120)
for i,r in enumerate(q.itertuples()):
    if r.answer_format!='number':continue
    qid=r.Index; current=base.loc[qid]
    lists=[list(map(int,current.evidence.split())),*[b[qid]['rank'][:24] for b in banks]]
    rr=Counter()
    for rank,w in zip(lists,(1.6,1.,1.)):
        for j,p in enumerate(rank):rr[p]+=w/(2+j)
    ordered,table,pool=options(r,list(rr),rr,current)
    old_options=[o['answer'] for o in extended.get(qid,[])]
    top=ordered[:120];oldrefs=current.evidence.split();xx=[];yy=[];outputs=[];trace_targets=[]
    if qid in gold:
        g=gold[qid];baseline=score.score_item(g,dict(answer=current.answer,evidence=oldrefs))['s']
        target=g['answer'];in_old=any(equal(a,target) for a in [current.answer,*old_options])
        relevant=[]
        for pr in prog.get(qid,[]):
            ids,args=pr['posts'],pr['args']
            if pr['op'] not in ('sum','diff','ratio','increase') or len(ids)!=2 or not set(ids)<=set(rr):continue
            if all(contains_number(arg,r.unit,{p:dict(text=posts.at[p,'text'])}) for p,arg in zip(ids,args)):
                relevant.append(pr)
        missing=frontier.at[qid,'answer_possible'].lower()=='false' and not in_old and not equal(current.answer,target)
        docs={p:dict(id=p,date=str(posts.at[p,'date']),text=posts.at[p,'text']) for p in g['_G'] if p in rr}
        packet=dict(question=r.question,unit=r.unit,format='number',date=r.asked_at)
        target_ops=missing and relevant and not any(contains_number(target,r.unit,{p:z}) and proof_score(target,packet,[z])>=.55 for p,z in docs.items())
        if target_ops:
            for pr in prog.get(qid,[]):
                ids,args=pr['posts'],pr['args']
                if not ids or not set(ids)<=set(docs) or len(args)!=2:continue
                calendar=pr['op'] in ('days','months','years')
                if len(ids)!=2 and not (len(ids)==1 and calendar and args[1]==r.asked_at):continue
                check=(lambda arg,p:published_date(arg,{}, {p:docs[p]})) if calendar else (lambda arg,p:contains_number(arg,r.unit,{p:docs[p]}))
                if all(check(arg,p) for arg,p in zip(args,ids)):
                    target_ops=not calendar
                    break
        def exact(trace,pr):
            _,_,ps,op,vals=trace
            if op!=pr['op']:return False
            actual=sorted(zip(ps,vals));expected=sorted(zip(pr['posts'],map(float,pr['args'])))
            return len(actual)==len(expected) and all(a==b and abs(c-d)<=1e-8*max(1.,abs(d)) for (a,c),(b,d) in zip(actual,expected))
        for tag in ('numbers',r.level,*(['missing'] if missing else []),*(['missing_retrieved_arithmetic'] if target_ops else [])):
            d=diagnostics[tag];d['n']+=1;d['op_trigger']+=bool(operators(r.question.lower(),r.unit));d['in_old']+=in_old
            if tag=='missing_retrieved_arithmetic':
                for op in set(pr['op'] for pr in relevant): d['formula_'+op]+=1
                d['requires_two_posts']+=all(len(set(pr['posts']))>1 for pr in relevant)
            d['right_operation']+=any(pr['op'] in operators(r.question.lower(),r.unit) for pr in relevant)
            d['both_normalized_mentions']+=any(all(any(m[1]==p and equal(m[0],arg) for m in pool) for p,arg in zip(pr['posts'],pr['args'])) for pr in relevant)
            match=next((j+1 for j,a in enumerate(ordered) if equal(a,target)),None)
            good=[j for j,a in enumerate(ordered,1) if equal(a,target) and any(exact(table[a],pr) for pr in relevant)]
            d['right_operand_pair_and_op']+=bool(good)
            d['right_operand_pair_and_op_top10']+=bool(good and min(good)<=10)
            d['right_operand_pair_and_op_top120']+=bool(good and min(good)<=120)
            d['generated']+=match is not None
            d['new']+=match is not None and not in_old
            for k in cuts:
                d['top'+str(k)]+=match is not None and match<=k
            d['correct_grounded_top120']+=any(equal(a,target) and set(table[a][2])<=set(g['_G']) for a in top)
    base_value,base_valid=score.norm(current.answer,'number')
    sources=[dict(date=str(posts.at[int(p),'date']),text=posts.at[int(p),'text']) for p in oldrefs]
    base_support=proof_score(current.answer,dict(format='number',unit=r.unit,question=r.question,date=r.asked_at),sources) if top else 0.
    base_catalog=next((1/(j+1) for j,v in enumerate(old_options) if equal(v,current.answer)),0.)
    for j,a in enumerate(top):
        if equal(a,current.answer):continue
        s,features,ps,_,_=table[a]
        refs=list(dict.fromkeys([*map(str,ps),*oldrefs]))[:5]
        feat=[*features,s-table[top[0]][0],j/max(len(top),1),next((1/(k+1) for k,v in enumerate(old_options) if equal(a,v)),0.),len(top),base_support,base_catalog,base_value in score.SPECIAL,np.log1p(abs(float(a)-base_value)) if isinstance(base_value,float) else -1.]
        xx.append(feat);outputs.append((a,' '.join(refs)))
        if qid in gold:yy.append(score.score_item(g,dict(answer=a,evidence=refs))['s']-baseline)
        if qid in gold:
            trace_targets.append(any(exact(table[a],v) for v in relevant))
    if xx:cases[i]=(np.asarray(xx),np.asarray(yy),outputs,np.array(trace_targets,dtype=int))
folds=reader_folds(train,groups,next(inputs.rglob('four-ids-0.json')).parent)
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
result=base.copy()
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

def ranker(keys):
    x=np.vstack([cases[i][0] for i in keys])
    trace=np.concatenate([cases[i][3] for i in keys])
    y=np.concatenate([cases[i][1] for i in keys])
    # Label exact verified operands separately from accidental numeric matches.
    t=np.where(trace,1.,np.where(y>.45,.30,0.))
    weights=np.concatenate([np.full(len(cases[i][1]),1/len(cases[i][1])**.5) for i in keys])
    return make_pipeline(StandardScaler(),Ridge(alpha=15)).fit(x,t,ridge__sample_weight=weights)

def choose(model,i):
    x,y,options,_=cases[i];p=model.predict(x);j=int(p.argmax())
    other=sorted(p,reverse=True)[1] if len(p)>1 else 0
    return j,[p[j],p[j]-other,x[j,1],x[j,2],x[j,5],x[j,6],x[j,7],
              x[j,10],x[j,-4],x[j,-3],x[j,-2],x[j,-1]]

audit=[]
with threadpool_limits(3):
    for fold,(fit,held) in enumerate(folds):
        use=np.array([i for i in fit if i in cases])
        group=groups.iloc[use].to_numpy()
        gate_x=[];gate_y=[];gate_w=[]
        for inner,valid in GroupKFold(3).split(use,groups=group):
            rank=ranker(use[inner])
            for i in use[valid]:
                j,features=choose(rank,i)
                gate_x.append(features);gate_y.append(cases[i][1][j]);gate_w.append(gold[q.index[i]]['_w'])
        # Estimate actual improvement using independent inner-fold proposals.
        gate=make_pipeline(StandardScaler(),Ridge(alpha=45)).fit(gate_x,gate_y,ridge__sample_weight=np.array(gate_w)/np.mean(gate_w))
        rank=ranker(use);switched=0
        for i in held:
            if i not in cases:continue
            j,features=choose(rank,i)
            if gate.predict([features])[0]>.04:
                result.loc[q.index[i]]=cases[i][2][j];switched+=1
        audit.append(dict(fold=fold,switched=switched,inner_n=len(gate_y),mean_proposal=float(np.mean(gate_y))))
def evaluate(f):return [score.score_item(g,dict(answer=f.at[k,'answer'],evidence=f.at[k,'evidence'].split())) for k,g in gold.items()]
a,b=evaluate(base),evaluate(result)
blocks=defaultdict(lambda:np.zeros(2))
for old,new in zip(a,b):blocks[groups.at[old['qid']]]+=old['w']*np.array([1.,new['s']-old['s']])
g=np.array(list(blocks.values()));boot=g[np.random.default_rng(42).integers(len(g),size=(2000,len(g)))].sum(1)
metrics=dict(base=score.total(a),S=score.total(b),coverage=diagnostics,fold_gate=audit,ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist())
for f,s in ((train,'-oof'),(test,'')):
    result.loc[f.index].to_csv(out/f'trace-policy{s}.csv')
    metrics['changed'+s]=int((base.loc[f.index].answer!=result.loc[f.index].answer).sum())
assert read(out/'trace-policy.csv').index.equals(read(data/'sample_submission.csv').index)
assert not submission.validate_rows(submission.read_csv(out/'trace-policy.csv',['qid','answer','evidence'],exact=True),submission.read_csv(data/'test.csv',['qid','answer_format']),set(posts.index))
assert all(str(posts.at[int(p),'date'])<=q.at[k,'asked_at'] for k,row in result.iterrows() for p in row.evidence.split())
(out/'trace-policy-metrics.json').write_text(json.dumps(metrics,indent=2))
