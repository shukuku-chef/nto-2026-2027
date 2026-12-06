"""Generate dated archive prefixes and evaluate their weak labels by held story."""
from collections import Counter,defaultdict
from datetime import date,timedelta
from functools import lru_cache
import json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

inputs=Path('/kaggle/input');out=Path('/kaggle/working')
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from split_by_ids import reader_folds
from focus_grounding import stems
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
groups=read(data/'train_groups.csv').loc[train.index,'group']
gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
base=pd.concat([read(next(inputs.rglob('yesno-routed-merged'+s+'.csv'))) for s in ('-oof','')])
posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text','channel']).set_index('post_id')
days=posts.date.astype(str).to_numpy();position={int(p):j for j,p in enumerate(posts.index)}
qs=pd.concat([train,test])
formats=('status','yesno')
labels={'status':['no_info','promised','done','postponed','cancelled'],'yesno':['no_info','promised','yes','no']}
def termset(s):return sorted(stems(s))
vectorizer=HashingVectorizer(analyzer=termset,n_features=2**19,alternate_sign=False,dtype=np.float32)
matrix=vectorizer.transform(posts.text)
cues=[re.compile(rx,re.I) for rx in ['планиру|намеч|ожида|обещ|должн|будет|предстоит','состоял|прош[её]л|открыли|запустили|завершили|заработал|начали','перенес|перенёс|отлож|позже|сдвинул','отмен|не состоится|отказались|не будет','уже|фактически|подтвердили','пока не|ещ[её] не|не удалось|неизвестно']]
def norm(q):return ' '.join(q.casefold().replace('ё','е').split())
def statekey(row):return (row.answer_format,norm(row.question),row.unit)
@lru_cache(maxsize=3)
def similarities(question):
    return (matrix@vectorizer.transform([question]).T).toarray().ravel()
@lru_cache(maxsize=2048)
def describe(question,until):
    s=similarities(question);allowed=np.flatnonzero(days<=until)
    if len(allowed):
        val=s[allowed];k=min(20,len(val));top=allowed[np.argsort(-val,kind='stable')[:k]]
        top=[j for j in top if s[j]>0]
    else:top=[]
    cutoff=date.fromisoformat(until)
    chunks=[]
    for j in top:
        row=posts.iloc[j];txt=max(re.split(r'(?<=[.!?])\s+|\n+',row.text),key=lambda t:len(stems(question)&stems(t))/(1+len(t)/340))
        age=(cutoff-date.fromisoformat(days[j])).days
        chunks.append((int(posts.index[j]),s[j],age,*[bool(rx.search(txt)) for rx in cues]))
    feature=[len(chunks),max([a[1] for a in chunks],default=0),min([a[2] for a in chunks],default=999)]
    for cue in range(len(cues)):
        active=[a for a in chunks if a[3+cue]]
        feature.extend([len(active)/20,max([a[1] for a in active],default=0),max([a[1]*np.exp(-a[2]/60) for a in active],default=0)])
    return np.array(feature),chunks

def generate(train,groups,gold,posts,out):
    days=posts.date.astype(str).to_numpy()
    position={int(p):j for j,p in enumerate(posts.index)}
    first_corpus_day=min(days)
    actual={};traj=defaultdict(list);confirmed=[];weak=[];counts=Counter();evidence_stories=defaultdict(set)
    for q,row in train.iterrows():
        g=groups.at[q]
        evidence_stories[g].update(gold[q]['_G'])
        if row.answer_format not in formats:continue
        ev=gold[q]['_G']
        assert all(days[position[p]]<=row.asked_at for p in ev)
        actual[q]=(row.asked_at,row.answer)
        traj[(g,*statekey(row))].append(q)

    stage_cues={label:re.compile(expr,re.I) for label,expr in {
        'promised':'планиру|намеч|ожида|обещ|должн|будет|предстоит',
        'done':'состоял|прош[её]л|открыли|запустили|завершили|заработал|начали',
        'postponed':'перенес|перенёс|отлож|позже|сдвинул','cancelled':'отмен|не состоится|отказались|не будет'}.items()}
    def potential_change(before,after,start,end,label):
        if label not in stage_cues:return None
        dates=[days[position[p]] for p in set(gold[after]['_G'])-set(gold[before]['_G'])
               if start<days[position[p]]<=end and stage_cues[label].search(str(posts.at[p,'text']))]
        return min(dates) if dates else None
    def movable(q,t):
        text=train.at[q,'question'].casefold().replace('ё','е')
        if re.search(r'\b(?:сегодня|вчера|завтра|позавчера|послезавтра|ныне|прошл(?:ой|ом) недел|эт(?:ой|ом) недел)',text):
            return False
        cutoff=date.fromisoformat(t)
        if any(int(y)>cutoff.year for y in re.findall(r'\b(20\d{2})\b',text)):return False
        return not any(x>t for x in re.findall(r'\b20\d{2}-\d{2}-\d{2}\b',text))
    def record(g,q,t,label,kind):
        # These are annotated, already-visible publications for a human audit.
        # Model features always retrieve over the dated public corpus independently.
        visible=sorted(p for p in evidence_stories[g] if days[position[p]]<=t)
        past=[o for o in groups.index[groups==g] if train.at[o,'asked_at']<t]
        prior_ids=sorted({pid for o in past for pid in gold[o]['_G'] if days[position[pid]]<=t})
        return dict(group=g,qid=q,cutoff=t,question=train.at[q,'question'],format=train.at[q,'answer_format'],
                    answer=label,kind=kind,source_window='publication_date <= cutoff',
                    retrospective_visible_story_post_ids=visible,prior_observation_citations=prior_ids)
    for (g,*_),ids in traj.items():
        by_day=defaultdict(list)
        for q in ids:by_day[actual[q][0]].append(q)
        dated=[]
        for t,keys in sorted(by_day.items()):
            ys=set(actual[q][1] for q in keys)
            if len(ys)!=1:
                counts['conflicting_same_day']+=1;continue
            dated.append((t,keys[0],ys.pop()))
        if not dated:continue
        for (a,qa,ya),(b,qb,yb) in zip(dated,dated[1:]):
            rec=record(g,qa,a,ya,'observed_earlier')
            rec['later']=record(g,qb,b,yb,'observed_later')
            confirmed.append(rec)
            counts[f"transition:{train.at[qb,'answer_format']}:{ya}->{yb}"]+=1
            counts[f"later_level:{train.at[qb,'level']}"]+=1
            if any(a<day<b for day in by_day):continue
            if ya!=yb:
                change=potential_change(qa,qb,a,b,yb)
                if change:
                    for low,high,source,label,kind in ((a,change,qa,ya,'hypothesis_before_change_report'),
                            (change,b,qb,yb,'hypothesis_after_change_report')):
                        low_date=date.fromisoformat(low);gap=date.fromisoformat(high)-low_date
                        if gap.days<2:continue
                        t=str(low_date+gap//2)
                        if movable(source,t):weak.append(record(g,source,t,label,kind))
                continue
            if (date.fromisoformat(b)-date.fromisoformat(a)).days<2:continue
            midpoint=date.fromisoformat(a)+(date.fromisoformat(b)-date.fromisoformat(a))//2
            if not movable(qa,str(midpoint)):
                counts['time_anchor_excluded']+=1;continue
            weak.append(record(g,qa,str(midpoint),ya,'hypothesis_same_between_equal_endpoints'))
        a,qa,ya=dated[0]; known=sorted(days[position[p]] for p in evidence_stories[g] if days[position[p]]<=a)
        if known and ya!='no_info':
            t=str(date.fromisoformat(known[0])-timedelta(days=1))
            if t>=first_corpus_day and t not in by_day and movable(qa,t):
                weak.append(record(g,qa,t,'no_info','hypothesis_before_first_annotated_story_post'))
        # Reconstruct each later observed label without reading it: hold the previous
        # state until an intervening annotated article appears. Score only the
        # identifiable subset for which this rule issues a prediction.
        for (a,qa,ya),(b,qb,yb) in zip(dated,dated[1:]):
            intervening=any(a<days[position[p]]<=b for p in evidence_stories[g])
            counts['adjacent_observations']+=1
            counts['carry_matches']+=int(ya==yb)
            if not intervening:
                counts['no_new_story_post']+=1;counts['no_new_story_post_matches']+=int(ya==yb)
    # Hide each observation's label AND its annotations when measuring how often
    # a synthetic label agrees with a real observation of the same story.
    checks=defaultdict(Counter)
    by_story=defaultdict(list)
    for q in train.index:by_story[groups.at[q]].append(q)
    def verify(rule,q,guessed):
        actual=gold[q]['answer']
        for key in ('all',train.at[q,'level'],train.at[q,'answer_format']):
            checks[rule][key+'_n']+=1
            checks[rule][key+'_correct']+=int(actual==guessed)
            if actual!=guessed:checks[rule]['confusion:'+key+':'+guessed+'->'+actual]+=1
    for (g,*_),ids in traj.items():
        for q in ids:
            t,actual_label=actual[q]
            rest={p for other in by_story[g] if other!=q for p in gold[other]['_G']}
            if rest and all(days[position[p]]>t for p in rest):
                verify('before_first_other_annotated_post',q,'no_info')
            earlier=sorted((actual[o][0],actual[o][1]) for o in ids if actual[o][0]<t)
            later=sorted((actual[o][0],actual[o][1]) for o in ids if actual[o][0]>t)
            if earlier:
                cut=earlier[-1][0]; prior={label for day,label in earlier if day==cut}
                if len(prior)!=1:continue
                label=prior.pop()
                verify('previous_observation',q,label)
                if not any(cut<days[position[p]]<=t for p in rest):
                    verify('previous_without_subsequent_annotated_post',q,label)
                if later and {label2 for day,label2 in later if day==later[0][0]}=={label}:
                    verify('interpolation_between_equal_observations',q,label)
            if earlier and later:
                left=next(o for o in ids if actual[o]==(cut,label))
                end=later[0][0];end_values={z for day,z in later if day==end}
                if len(end_values)==1:
                    finish=end_values.pop();right=next(o for o in ids if actual[o]==(end,finish))
                    change=potential_change(left,right,cut,end,finish)
                    if change:
                        verify('change_from_other_observed_report',q,label if t<change else finish)

    def dump(name,records):
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    dump('prefix-confirmed.jsonl',confirmed);dump('prefix-hypotheses.jsonl',weak)
    summary=dict(hidden_observation_checks=dict(checks),observed=dict(counts),n_trajectories=len(traj),confirmed_pairs=len(confirmed),weak_kinds=dict(Counter(r["kind"] for r in weak)))
    real_mix=Counter()
    for q in actual:
        real_mix[f"{train.at[q,'answer_format']}:{train.at[q,'level']}:{gold[q]['answer']}"]+=1
    synthetic_mix=Counter()
    for r in weak:
        q=r['qid']
        synthetic_mix[f"{r['kind']}:{train.at[q,'answer_format']}:{r['answer']}"]+=1
    # Distances to retrospective annotated documents describe the original
    # cutoff schedule. They never enter the blind predictor.
    timing=defaultdict(Counter)
    def agebin(days):
        if days==0:return 'same_day'
        if days<=3:return '1_to_3'
        if days<=14:return '4_to_14'
        if days<=60:return '15_to_60'
        return 'over_60'
    for q,(t,label) in actual.items():
        g=groups.at[q];cut=date.fromisoformat(t)
        all_days=sorted({days[position[pid]] for pid in evidence_stories[g]})
        older=[d for d in all_days if d<=t];newer=[d for d in all_days if d>t]
        wanted=timing[f"{train.at[q,'answer_format']}:{train.at[q,'level']}:{label}"]
        wanted['n']+=1
        wanted['previous_'+(agebin((cut-date.fromisoformat(older[-1])).days) if older else 'none')]+=1
        wanted['next_'+(agebin((date.fromisoformat(newer[0])-cut).days) if newer else 'none')]+=1
    summary['cutoff_timing_relative_to_story_evidence']=dict(timing)
    summary['observed_label_counts_by_level']=dict(real_mix)
    summary['hypothetical_label_counts']=dict(synthetic_mix)
    summary['observed_groups']=len({groups.at[q] for q in actual})
    summary['groups_with_two_observations']=len({r['group'] for r in confirmed})
    changed=[r for r in confirmed if r['answer']!=r['later']['answer']]
    summary['groups_with_confirmed_transition']=len({r['group'] for r in changed})
    summary['changed_pairs']=len(changed)
    summary['observed_transitions_by_level']=dict(Counter(
        f"{train.at[r['later']['qid'],'level']}:{r['format']}:{r['answer']}->{r['later']['answer']}"
        for r in confirmed))
    # Разные формулировки в одном сюжете могут спрашивать о разных объектах.
    # Храним похожие пары отдельно для проверки, без синтетической метки.
    variants=[]
    function_words={'какой','какая','каком','каков','какова','события','статус','стадии',
                    'состоянии','находится','укажите','назовите','мероприятия','известно'}
    def signature(q):
        text=norm(train.at[q,'question'])
        terms=set(re.findall(r'[а-яa-z]{4,}',text))-function_words
        return {word[:5] for word in terms}, sorted(re.findall(r'\d+',text)),set(text.split())&{'не','без'}
    for g,ids in by_story.items():
        active=sorted((q for q in ids if q in actual),key=lambda q:actual[q][0])
        for i,left in enumerate(active):
            terms,numbers,negation=signature(left)
            for right in active[i+1:]:
                if train.at[left,'answer_format']!=train.at[right,'answer_format'] or train.at[left,'unit']!=train.at[right,'unit']:continue
                if actual[left][0]==actual[right][0] or norm(train.at[left,'question'])==norm(train.at[right,'question']):continue
                other,digits,neg=signature(right)
                if digits!=numbers or neg!=negation or len(other&terms)<4:continue
                overlap=len(other&terms)/len(other|terms)
                if overlap<.73:continue
                variants.append(dict(group=g,earlier=left,later=right,term_jaccard=round(overlap,3),
                                     earlier_cutoff=actual[left][0],later_cutoff=actual[right][0],
                                     format=train.at[right,'answer_format'],later_level=train.at[right,'level'],
                                     earlier_answer=actual[left][1],later_answer=actual[right][1],
                                     shared_citation=bool(set(gold[left]['_G']) & set(gold[right]['_G']))))
    dump('prefix-potential-paraphrases.jsonl',variants)
    summary['hypothetical_paraphrase_pair_counts']=dict(Counter(
        f"{r['later_level']}:{r['format']}:{r['earlier_answer']}->{r['later_answer']}" for r in variants))
    summary['hypothetical_paraphrase_total']=len(variants)
    summary['hypothetical_paraphrase_shared_citation']=sum(r['shared_citation'] for r in variants)
    (out/'prefix-observations.json').write_text(json.dumps(summary,indent=2))
    return actual,weak,summary

actual,weak,summary=generate(train,groups,gold,posts,out)
features={q:describe(row.question,row.asked_at) for q,row in qs.iterrows() if row.answer_format in formats}
weakfeatures=[describe(train.at[r['qid'],'question'],r['cutoff'])[0] for r in weak]
results={n:base.copy() for n in ('real','augmented')}
folds=reader_folds(train,groups,next(inputs.rglob('four-ids-0.json')).parent)
folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
for fit,held in folds:
    gs=set(groups.iloc[fit])
    for fmt in formats:
        ids=[train.index[i] for i in fit if train.answer_format.iat[i]==fmt]
        x=[features[q][0] for q in ids];y=[gold[q]['answer'] for q in ids]
        for name,f in results.items():
            w=np.ones(len(x)).tolist();xx=list(x);yy=list(y)
            if name=='augmented':
                for rec,feat in zip(weak,weakfeatures):
                    if rec['group'] in gs and train.at[rec['qid'],'answer_format']==fmt:
                        xx.append(feat);yy.append(rec['answer']);w.append(.15)
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=500)).fit(xx,yy,logisticregression__sample_weight=w)
            for i in held:
                row=qs.iloc[i];q=qs.index[i]
                if row.answer_format!=fmt:continue
                feat,chunks=features[q];pp=model.predict_proba([feat])[0];j=pp.argmax()
                options=model.classes_.tolist();alt=options[j];prev=base.at[q,'answer']
                oldp=pp[options.index(prev)] if prev in options else 0
                if alt==prev or pp[j]<.75 or pp[j]-oldp<.45:continue
                idx={'promised':0,'done':1,'postponed':2,'cancelled':3,'yes':4,'no':5}.get(alt)
                if idx is None and alt!='no_info':continue
                docs=sorted((r for r in chunks if idx is not None and r[3+idx]),key=lambda r:-r[1]*np.exp(-r[2]/60))
                if alt!='no_info' and not docs:continue
                cites=[] if alt=='no_info' else list(dict.fromkeys([str(docs[0][0]),*base.at[q,'evidence'].split()]))[:5]
                f.loc[q]=alt,' '.join(cites)
def assess(f):
    return [score.score_item(g,dict(answer=f.at[q,'answer'],evidence=f.at[q,'evidence'].split())) for q,g in gold.items()]
a=assess(base)
report={**summary,'base':score.total(a)}
for name,f in results.items():
    b=assess(f);cells=defaultdict(lambda:np.zeros(2))
    for u,v in zip(a,b):cells[groups.at[u['qid']]]+=u['w']*np.array([1.,v['s']-u['s']])
    cells=np.array(list(cells.values()));boot=cells[np.random.default_rng(42).integers(len(cells),size=(2000,len(cells)))].sum(1)
    report[name]=dict(S=score.total(b),changes=int((f.loc[train.index].answer!=base.loc[train.index].answer).sum()),ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist())
    report[name]['stages_by_level']={level:dict(n=len(rows),before=score.total([u for u in a if u['qid'] in rows]),after=score.total([u for u in b if u['qid'] in rows])) for level in ('medium','heavy') if (rows:={q for q in actual if train.at[q,'level']==level})}
    report[name]['folds']=[]
    for _,held in folds[:-1]:
        ids=set(train.index[held])
        aa=[z for z in a if z['qid'] in ids];bb=[z for z in b if z['qid'] in ids]
        report[name]['folds'].append(dict(n=len(ids),baseline=score.total(aa),score=score.total(bb)))
    for sub,suffix in ((train,'-oof'),(test,'')):f.loc[sub.index].to_csv(out/f'prefix-{name}{suffix}.csv')
    assert read(out/f'prefix-{name}.csv').index.equals(read(data/'sample_submission.csv').index)
    assert not submission.validate_rows(submission.read_csv(out/f'prefix-{name}.csv',['qid','answer','evidence'],exact=True),submission.read_csv(data/'test.csv',['qid','answer_format']),set(posts.index))
    assert all(days[position[int(p)]]<=qs.at[q,'asked_at'] for q,r in f.iterrows() for p in r.evidence.split())
assert abs(report['base']-59.74235)<.0001
(out/'prefix-metrics.json').write_text(json.dumps(report,indent=2))
