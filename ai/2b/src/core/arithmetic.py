"""Rank extracted quantities and short arithmetic expressions from the retrieved history."""
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
import argparse,re,sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import score
tr,te=[pd.read_csv(root/'data'/f'{p}.csv',dtype=str,keep_default_na=False) for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
parser=argparse.ArgumentParser()
parser.add_argument('--retrieval-dir',default='colab')
parser.add_argument('--save-candidates',type=int,default=0)
parser.add_argument('--diagnose-ground-truth',action='store_true')
args=parser.parse_args()
source=root/args.retrieval_dir
ret=pd.concat([pd.read_csv(source/f,dtype=str,keep_default_na=False) for f in ('hybrid-oof.csv','hybrid.csv')]).set_index('qid').loc[qs.qid].reset_index()
cor=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
month_names=['январ','феврал','март','апрел','ма','июн','июл','август','сентябр','октябр','ноябр','декабр']
small={'ноль':0,'один':1,'одна':1,'одно':1,'два':2,'две':2,'три':3,'четыре':4,'пять':5,'шесть':6,'семь':7,'восемь':8,'девять':9,'десять':10,'половина':.5}
date_pattern=r'\b([0-3]?\d)[./]([01]?\d)(?:[./](20\d\d|\d\d))?\b|\b([0-3]?\d)\s+([а-яё]+)(?:\s+(20\d\d))?'
def dates(text,pub):
    yield pub,0,0
    for m in re.finditer(date_pattern,text):
        if m[1]:
            d,k,y=int(m[1]),int(m[2]),int(m[3] or pub.year)
            if y<100:y+=2000
        else:
            k=next((n for n,mn in enumerate(month_names,1) if m[5].startswith(mn)),0)
            d,y=int(m[4]),int(m[6] or pub.year)
        try:yield date(y,k,d),m.start(),1
        except ValueError:continue
    for word,delta in [('вчера',-1),('сегодня',0),('завтра',1),('послезавтра',2)]:
        for m in re.finditer(r'\b'+word+r'\b',text):yield pub+timedelta(days=delta),m.start(),2
def tokens(s):return {w[:4] for w in re.findall(r'[а-яё]{3,}',s.lower())}
def scale(s):
    for pattern,factor in [(r'млрд|миллиард',1e9),(r'млн|миллион',1e6),(r'тыс|тысяч',1000)]:
        if re.search(pattern,s):return factor
    return 1.
def clean(x):
    return str(int(x)) if x==int(x) else format(x,'.8g')
def build(r,retrieved):
    fmt=r.answer_format
    question=r.question.lower();q=tokens(question)
    unit=r.unit.lower();ut=tokens(unit);asked=date.fromisoformat(r.asked_at)
    time_type=next((n for n,pat in enumerate([r'дн|сут|день',r'месяц',r'лет|год',r'недел'],1) if re.search(pat,unit)),0)
    flags=[float(bool(re.search(p,question))) for p in ['на сколько','во сколько','сколько раз','между','прош','раньше','позже','всего','полных','измен','разниц','стои','обещ','дол','после','до ']]
    flags+= [float(time_type==n) for n in range(5)]+[float(w in unit) for w in ['руб','млн','тыс','%','человек','мест']]
    pool=defaultdict(list)
    events=[];values=[]
    def add(answer,kind,rank,ov,near,unit_ok,pos,extra=0):
        if isinstance(answer,(int,float,np.number)):
            if not np.isfinite(answer) or abs(answer)>1e13:return
            ans=clean(float(answer));mag=np.log1p(abs(answer))
        else:ans=str(answer);mag=0
        pool[ans].append([kind,rank,ov,near,unit_ok,pos,extra,mag])
    passages=[(str(cor.loc[int(j),'text']).lower().replace('\xa0',' '),cor.loc[int(j),'date']) for j in retrieved.split()]
    passages.append((question,asked))
    for rank,(text,pub) in enumerate(passages):
        pub=pd.Timestamp(pub).date()
        assert pub<=asked
        for d,p,k in dates(text,pub):
            win=text[max(0,p-95):p+100];ov=len(q&tokens(win))
            events.append((d,rank,ov,k))
            if fmt=='date':add(d,10+k,rank,ov,len(q&tokens(text[:150])),0,p/max(1,len(text)),(d-pub).days)
        if fmt!='number':continue
        for m in re.finditer(r'(?<!\w)\d+(?: \d{3})*(?:[.,]\d+)?|\b(?:'+ '|'.join(small)+r')\b',text):
            val=small.get(m[0])
            if val is None:val=float(m[0].replace(' ','').replace(',','.'))
            p=m.start();after=text[m.end():m.end()+28];win=text[max(0,p-100):m.end()+100]
            ov=len(q&tokens(win));near=len(q&tokens(text[max(0,p-35):m.end()+40]))
            ok=len(ut&tokens(after)) or int(bool('%' in unit and '%' in after[:4]))
            pos=p/max(1,len(text));year=float(1900<=val<=2100)
            add(val,0,rank,ov,near,ok,pos,year)
            factor=scale(after[:19])/scale(unit)
            if factor!=1:add(val*factor,1,rank,ov,near,ok,pos,year)
            values.append((2*ok+.2*ov+.08*near-.4*rank-.3*year,val,rank,ov,ok))
    if fmt=='number':
        if time_type:
            events=sorted(events,key=lambda x:(x[1]-.35*x[2],x[3]))[:30]
            for i,(a,ra,ova,ka) in enumerate(events):
                for b,rb,ovb,kb in events[:i]:
                    if a==b:continue
                    a0,b0=sorted((a,b))
                    days=(b0-a0).days
                    mm=(b0.year-a0.year)*12+b0.month-a0.month-(b0.day<a0.day)
                    v=[0,days,mm,mm//12,days//7][time_type]
                    add(v,4,max(ra,rb),ova+ovb,0,1,0,ka+kb)
                    if time_type==1:add(v+1,5,max(ra,rb),ova+ovb,0,1,0,ka+kb)
        vals=sorted(values,reverse=True)[:13]
        for i,(_,a,ra,oa,ua) in enumerate(vals):
            for _,b,rb,ob,ub in vals[:i]:
                if a==b:continue
                for k,v in [(6,abs(a-b)),(7,a+b),(8,max(a,b)/max(1e-6,min(a,b)))]:
                    add(v,k,max(ra,rb),oa+ob,0,ua+ub,0,0)
    add('no_info',20,5,0,0,0,0)
    add('promised',21,5,0,0,0,0)
    matrix=[];answers=list(pool)
    for a in answers:
        occ=np.asarray(pool[a]);best=max(pool[a],key=lambda z:z[4]*1.6+z[2]*.2-z[1]*.7-(z[0]>=4)*.5)
        kinds=set(occ[:,0])
        matrix.append([*best,len(occ),len(set(occ[:,1])),occ[:,1].min(),occ[:,2].max(),occ[:,4].max(),len(pool),float(fmt=='date'),*[float(k in kinds) for k in [0,1,4,5,6,7,8,10,11,12,20,21]],*flags])
    return answers,np.asarray(matrix)
def correct(a,g,f):
    p,_=score.norm(a,f);gold,_=score.norm(g,f)
    return score.correct(p,gold,f)
pools={i:build(r,ret.evidence.iloc[i]) for i,r in enumerate(qs.itertuples()) if r.answer_format in ('number','date')}
if args.diagnose_ground_truth:
    for fmt in ('number','date'):
        questions=tr[tr.answer_format==fmt]
        result=[]
        for i,r in questions.iterrows():
            evidence=' '.join(j for j in r.evidence.split() if str(cor.loc[int(j),'date'])<=r.asked_at)
            a=pools[i][0];oracle=build(r,' '.join(evidence.split()[:5]))[0]
            result.append([any(correct(v,r.answer,fmt) for v in seq) for seq in (a,oracle)])
        print('Full candidate recall with retrieved/oracle evidence',fmt,len(result),np.mean(result,axis=0),flush=True)
    raise SystemExit(0)
groups=tr.merge(pd.read_csv(root/'data/train_groups.csv'),on='qid')['group']
gold={g['id']:g for g in score.load_gold([str(root/'data/train.csv')])}
out=ret.copy();confidence=np.zeros(len(qs));candidate_lists={}
def fit_predict(train,valid):
    xx=[];yy=[];ww=[]
    for i in train:
        if i not in pools:continue
        a,x=pools[i]
        ok=np.array([correct(v,tr.answer.iloc[i],tr.answer_format.iloc[i]) for v in a])
        xx.append(x);yy.extend(ok);ww.extend([1/np.sqrt(len(a))]*len(a))
    model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,min_samples_leaf=35,l2_regularization=6,random_state=42)
    model.fit(np.vstack(xx),yy,sample_weight=ww)
    for i in valid:
        if i not in pools:continue
        a,x=pools[i];s=model.predict_proba(x)[:,1];k=np.argmax(s)
        out.loc[i,'answer']=a[k];confidence[i]=s[k]
        if args.save_candidates:
            ranked=np.argsort(-s,kind='stable')[:args.save_candidates]
            candidate_lists[str(qs.qid.iloc[i])]=[str(a[j]) for j in ranked]
for a,b in GroupKFold(4).split(tr,groups=groups):fit_predict(a,b)
fit_predict(np.arange(len(tr)),np.arange(len(tr),len(qs)))
def evaluate(df):
    return score.total([score.score_item(gold[r.qid],dict(answer=r.answer,evidence=r.evidence.split())) for r in df.itertuples() if r.qid in gold])
for threshold in [0,.1,.2,.3,.45,.6]:
    selected=out.copy()
    mask=confidence<threshold;selected.loc[mask,'answer']=ret.loc[mask,'answer']
    print('min confidence',threshold,'OOF',evaluate(selected),flush=True)
out.iloc[:len(tr)].to_csv(root/'arithmetic-oof.csv',index=False)
out.iloc[len(tr):].to_csv(root/'arithmetic.csv',index=False)
np.save(root/'arithmetic-confidence.npy',confidence)
if args.save_candidates:
    import json
    (root/'arithmetic-candidates.json').write_text(json.dumps(candidate_lists,ensure_ascii=False))
