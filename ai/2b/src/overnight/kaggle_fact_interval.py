from collections import Counter, defaultdict
from datetime import date,timedelta
from pathlib import Path
import json,re,sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

inp=Path('/kaggle/input')
out=Path('/kaggle/working')
root=next(inp.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inp.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from compact_pointer import events,operator
from quantities import calendar,dates
from focus_grounding import stems
from split_by_ids import reader_folds

cut=re.compile(r'(?<=[!?])\s+|(?<=[а-яa-z0-9][.])\s+(?=[А-ЯA-Z«])|\n+')
past=re.compile(r'состоял|прош[её]л|открыли|завершили|было|объявил|начали|запустили')
future=re.compile(r'состоится|откроется|начн[её]тся|пройд[её]т|назначен|запланир')
relative=re.compile(r'(?:(через)\s+)?(\d{1,3}|два|две|три|четыре|пять)\s+(дн(?:я|ей)|недел[июь])(?:\s+(назад|спустя|позже))?')
quant={'два':2,'две':2,'три':3,'четыре':4,'пять':5}
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
def tokens(s):
    return sorted(stems(s))
def fact_dates(line,pub):
    result={}
    explicit=list(calendar.finditer(line))
    for day,pos,kind in dates(line,pub):
        if kind in (1,2,3) and abs((day-pub).days)<850:
            d=day
            omitted=any(m.start()==pos and m[3] is None and m[6] is None for m in explicit)
            before=line[max(0,pos-60):pos];after=line[pos:pos+75]
            context=before+' '+after
            if omitted and past.search(context) and not future.search(context) and (d-pub).days>180:
                try:d=d.replace(year=d.year-1)
                except ValueError:pass
            elif omitted and future.search(context) and not past.search(context) and (pub-d).days>180:
                try:d=d.replace(year=d.year+1)
                except ValueError:pass
            result[d.toordinal()]=kind if d==day else 6
        if kind==4 and 'следующ' in line[max(0,pos-18):pos]:result[day.toordinal()]=7
        if kind in (4,5) and 'прошл' in line[max(0,pos-18):pos] and day<pub:result[day.toordinal()]=7
    for m in relative.finditer(line):
        if not (m[1] or m[4]=='назад'):continue
        n=quant.get(m[2],int(m[2]) if m[2].isdigit() else 0)
        offs=n*(7 if m[3].startswith('нед') else 1)*(1 if m[1] else -1)
        result[(pub+timedelta(days=offs)).toordinal()]=8
    for raw in re.findall(r'(?<!\d)20\d\d-[01]\d-[0-3]\d(?!\d)',line):
        try:result[date.fromisoformat(raw).toordinal()]=1
        except ValueError:pass
    return list(result.items())[:12]

def elapsed(a,b,unit):
    if unit=='days':return b-a
    l,r=date.fromordinal(a),date.fromordinal(b)
    m=(r.year-l.year)*12+r.month-l.month-int(r.day<l.day)
    return m if unit=='months' else m//12

def run():
    train,test=(read(data/f'{s}.csv') for s in ('train','test'))
    q=pd.concat([train,test])
    base=pd.concat([read(next(inp.rglob(f'yesno-routed-merged{s}.csv'))) for s in ('-oof','')]).loc[q.index]
    posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    pub=posts.date.astype(str).to_dict()
    groups=read(data/'train_groups.csv').loc[train.index,'group']
    folds=reader_folds(train,groups,next(inp.rglob('four-ids-0.json')).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
    texts=[];info=[]
    cache={}
    for pid,row in posts.iterrows():
        day=cache.setdefault(str(row.date),date.fromisoformat(str(row.date)))
        for text in dict.fromkeys(cut.split(row.text)):
            if len(text)<12:continue
            for start in range(0,min(len(text),3600),300):
                passage=text[max(0,start-42):start+300].lower().replace('ё','е')
                mentions=fact_dates(passage,day)
                if mentions:
                    texts.append(passage);info.append((pid,day.toordinal(),mentions))
    print('Dated excerpts',len(texts),flush=True)
    tf=TfidfVectorizer(tokenizer=tokens,token_pattern=None,min_df=2,max_features=140000,dtype=np.float32)
    xx=tf.fit_transform(texts)
    stamps=np.array([v[1] for v in info])
    starts={};coverage=Counter(); eligible=set()
    for i,row in enumerate(q.itertuples()):
        op=operator(row.unit)
        if row.answer_format!='number' or not op or not re.search(r'прош|отдел|между|после|перед|до |спустя|раньше|позже|длил|от |с момента|занял',row.question.lower()):continue
        key=row.Index
        eligible.add(key)
        r0,r1=events(row.question)
        cutday=date.fromisoformat(row.asked_at).toordinal()
        current=base.loc[key]
        old=list(map(int,current.evidence.split()))
        sims=(xx@tf.transform([r0,r1,row.question]).T).toarray()
        primary=[];roles=[]
        for side in range(2):
            weights=sims[:,side]+.45*sims[:,2]
            weights[stamps>cutday]=-1
            keep=np.argpartition(-weights,36)[:36]
            keep=keep[np.argsort(-weights[keep],kind='stable')]
            roles.append([(info[k],float(weights[k]),sims[k,side]-sims[k,1-side],set(tokens(texts[k]))) for k in keep if weights[k]>0])
        candidates={}
        report=set()
        for (lp,ls,ld),lw,lmargin,lt in roles[0]:
            for (rp,rs,rd),rw,rmargin,rt in roles[1]:
                common=len(lt&rt)/max(1,len(lt|rt))
                if ls<=rs:report.add(elapsed(ls,rs,op))
                for a,ak in ld:
                    for b,bk in rd:
                        if not a<b<=cutday:continue
                        n=elapsed(a,b,op)
                        if n<0:continue
                        f=[min(lw,rw),lw+rw,lmargin+rmargin,common,lp==rp,int(lp in old)+int(rp in old),
                           ak,bk,abs(a-ls),abs(b-rs),np.log1p(n),abs(ls-rs),op=='days',op=='months',
                           r0!=r1,ls<rs,ak in (6,7,8) or bk in (6,7,8)]
                        rank=min(lw,rw)+.28*(lw+rw)+.13*common+.05*(lmargin+rmargin)
                        if n not in candidates or rank>candidates[n][0]:candidates[n]=(rank,f,lp,rp)
        ranked=sorted(candidates.items(),key=lambda z:-z[1][0])[:28]
        features=[];opts=[];ys=[]
        if key in gold:
            g=gold[key];gval=score.norm(g['answer'],'number')[0]
            direct=lambda n:score.correct(float(n),gval,'number')
            coverage['eligible']+=1
            fact_hit=any(direct(n) for n in candidates)
            pub_hit=any(direct(n) for n in report)
            coverage['any_fact']+=int(fact_hit);coverage['any_pub']+=int(pub_hit)
            coverage['fact_only']+=int(fact_hit and not pub_hit)
            coverage['pub_only']+=int(pub_hit and not fact_hit)
            grounded=[(n,t) for n,t in ranked if direct(n) and {t[2],t[3]}<=set(g['_G'])]
            coverage['grounded_top28']+=bool(grounded)
            coverage['grounded_with_wrong_post_date']=coverage['grounded_with_wrong_post_date']+any(not direct(elapsed(date.fromisoformat(pub[t[2]]).toordinal(),date.fromisoformat(pub[t[3]]).toordinal(),op)) for n,t in grounded)
            if g['level']=='heavy':
                coverage['heavy']+=1
                coverage['heavy_fact_only']+=int(fact_hit and not pub_hit)
                coverage['heavy_pub_only']+=int(pub_hit and not fact_hit)
            previous=score.score_item(g,dict(answer=current.answer,evidence=old))['s']
        oldval=score.norm(current.answer,'number')[0]
        for j,(n,(rank,feat,p1,p2)) in enumerate(ranked):
            ids=list(dict.fromkeys([p1,p2,*old]))[:5]
            agree=score.correct(float(n),oldval,'number')
            features.append([*feat,rank,1/(1+j),agree,n in report,len(candidates)])
            opts.append((str(n),ids))
            if key in gold:
                ys.append(score.score_item(g,dict(answer=str(n),evidence=ids))['s']-previous)
        if opts: starts[i]=(np.asarray(features),opts,np.array(ys))
    result=base.copy()
    for fit,held in folds:
        x=[starts[i][0] for i in fit if i in starts]
        y=[starts[i][2] for i in fit if i in starts]
        if len(y)<12:continue
        reg=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=6,l2_regularization=8,min_samples_leaf=55,random_state=42).fit(np.vstack(x),np.concatenate(y))
        for i in held:
            if i not in starts:continue
            x,opts,_=starts[i]
            scores=reg.predict(x)
            j=int(scores.argmax())
            if scores[j]>.12:
                ans,ids=opts[j]
                result.loc[q.index[i]]=[ans,' '.join(map(str,ids))]
    pred=result.loc[test.index]
    assert pred.index.equals(read(data/'sample_submission.csv').index)
    assert not submission.validate_rows(pred.reset_index().to_dict('records'),test.reset_index().to_dict('records'),posts.index)
    assert all(pub[int(p)]<=test.at[key,'asked_at'] for key,ev in pred.evidence.items() for p in ev.split())
    report=dict(coverage=dict(coverage),n_sentences=len(info),eligible_with_candidates=len(starts))
    blocks=defaultdict(lambda:np.zeros(2))
    for name,frame in [('baseline',base),('fact',result)]:
        items=[]
        for key,g in gold.items():
            r=score.score_item(g,dict(answer=frame.at[key,'answer'],evidence=frame.at[key,'evidence'].split()))
            items.append(r);blocks[groups.at[key]] += [g['_w'] if name=='baseline' else 0,g['_w']*r['s']*(-1 if name=='baseline' else 1)]
        report[name]=score.total(items)
        report[name+'_eligible']=score.total([z for z in items if z['qid'] in eligible])
        report[name+'_heavy_eligible']=score.total([z for z in items if z['qid'] in eligible and z['level']=='heavy'])
    arr=np.stack(list(blocks.values()));boot=arr[np.random.default_rng(42).integers(len(arr),size=(2000,len(arr)))].sum(1)
    report.update(ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),changed_oof=int((result.loc[train.index]!=base.loc[train.index]).any(axis=1).sum()),changed_test=int((pred!=base.loc[test.index]).any(axis=1).sum()))
    result.loc[train.index].to_csv(out/'fact-interval-oof.csv');pred.to_csv(out/'fact-interval.csv')
    (out/'fact-interval-metrics.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
with threadpool_limits(4):run()
