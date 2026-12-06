"""Rank numbers and dates by the two passages that support a calculation."""
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import math
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

here = Path(__file__).resolve().parent
data = here/'data'
sys.path.insert(0,str(data))
import score

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')

months = 'январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр'.split()
week = 'понедельник вторник сред четверг пятниц суббот воскресень'.split()
written = {'один':1,'одна':1,'два':2,'две':2,'три':3,'четыре':4,'пять':5,'шесть':6,'семь':7,
           'восемь':8,'девять':9,'десять':10,'полтора':1.5,'половину':.5,'дважды':2,'трижды':3}
numbers = re.compile(r'(?<!\w)\d+(?:[ \xa0]\d{3}(?!\d))*(?:[.,]\d+)?|\b(?:'+'|'.join(written)+r')\b')
calendar = re.compile(r'\b(\d{1,2})\s+(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)(?:\s+(20\d\d))?|\b(\d{1,2})[./](\d{1,2})(?:[./](20\d\d|\d\d))?\b')
def dates(text,pub):
    yield pub,0,0
    for m in calendar.finditer(text):
        if m[1]:
            day = int(m[1])
            month = next(j+1 for j,t in enumerate(months) if m[2].startswith(t))
            year = int(m[3] or pub.year)
        else:
            day,month,year = int(m[4]),int(m[5]),int(m[6] or pub.year)
            if year<100: year += 2000
        try: d = date(year,month,day)
        except ValueError: continue
        yield d,m.start(),1
        left = re.search(r'(\d{1,2})\s*(?:по|и|[-–])\s*$',text[:m.start()])
        if left:
            try: d = date(year,month,int(left[1]))
            except ValueError: continue
            yield d,left.start(),2
    for word,offset in [('сегодня',0),('вчера',-1),('завтра',1),('послезавтра',2),('позавчера',-2)]:
        for m in re.finditer(r'\b'+word+r'\b',text):
            yield pub+timedelta(days=offset),m.start(),3
    for j,w in enumerate(week):
        for m in re.finditer(r'\b'+w+r'\w*\b',text):
            forward = (j-pub.weekday())%7
            yield pub+timedelta(days=forward),m.start(),4
            if forward: yield pub+timedelta(days=forward-7),m.start(),5

def words(text):
    return {w[:4] for w in re.findall('[а-я]{3,}',text.lower().replace('ё','е'))}

def factor(s):
    if re.search('млрд|миллиард',s): return 1e9
    if re.search('млн|миллион',s): return 1e6
    if re.search('тыс',s): return 1e3
    return 1

def temporal_unit(unit):
    for i,pat in enumerate(['дн|день|сут','месяц','недел','лет|год'],1):
        if re.search(pat,unit): return i
    return 0

def clean(value):
    return str(int(value)) if value==int(value) else format(value,'.8g')

def candidates(r,posts,trace_keys=None,rich=False,programs=False):
    fmt,question,unit = r.answer_format,r.question.lower(),r.unit.lower()
    asked = date.fromisoformat(r.asked_at)
    qt = words(question)
    halves = re.split(r'\b(?:и|до|после|чем|по сравнению с|когда|от момента|с момента)\b',question)
    left,right = words(halves[0]),words(halves[-1])
    time_unit = temporal_unit(unit)
    tokens = words(unit)
    flags = [float(bool(re.search(p,question))) for p in
             ['на сколько','во сколько','между','после','до ','разниц','всего','сумм','прош','полны','больше','меньше','измен','раза','процент','раньше','позже','план','впервые','последн']]
    flags += [float(time_unit==j) for j in range(5)]
    flags += [float(x in unit) for x in ('руб','человек','млн','тыс','раз','%')]
    found = defaultdict(list)
    traces = defaultdict(dict)
    events,values = [],[]
    def add(answer,op,a,b=None):
        if b is None: b = a
        if isinstance(answer,(int,float)):
            if not math.isfinite(answer) or abs(answer)>1e13: return
            magnitude = math.log1p(abs(answer))
            key = clean(answer)
        else:
            magnitude,key = 0,str(answer)
        # Each mention contains source rank, distance to D, lexical match and type.
        quality = a[0]+b[0]+.16*max(a[4]+b[5],a[5]+b[4])
        if trace_keys is not None and key in trace_keys and len(a)>10 and len(b)>10:
            detail=(op,a[1],a[9],str(a[10]),b[1],b[9],str(b[10]))
            traces[key][detail]=max(quality,traces[key].get(detail,-1000))
        found[key].append([quality,op,min(a[1],b[1]),max(a[1],b[1]),a[1]==b[1],
                           min(a[2],b[2]),max(a[2],b[2]),a[3]+b[3],a[4]+b[4],a[5]+b[5],
                           a[6]+b[6],min(a[7],b[7]),max(a[7],b[7]),a[8],b[8],magnitude])
    for rank,(text,pub) in enumerate(posts+[(question,asked)]):
        text = text.lower().replace('ё','е').replace('\xa0',' ')
        is_question = rank==len(posts)
        def mention(pos,kind,unit_match):
            window = words(text[max(0,pos-105):pos+105])
            match = len(qt&window)
            age = (asked-pub).days
            loc = pos/max(1,len(text))
            strength = .28*match + 1.7*unit_match-.32*rank-.15*math.log1p(age)
            if is_question: strength = min(strength,1.8)
            return [strength,rank,age,match,len(left&window),len(right&window),unit_match,loc,kind]
        for d,pos,kind in dates(text,pub):
            a = mention(pos,kind,0)+[pos,d]
            events.append((d,a))
            if fmt=='date': add(d,kind,a)
        if fmt!='number': continue
        for m in numbers.finditer(text):
            value = written.get(m[0])
            if value is None: value = float(''.join(m[0].split()).replace(',', '.'))
            after = text[m.end():m.end()+35]
            unit_match = len(tokens&words(after[:20]))+('%' in unit and '%' in after[:5])
            mult = re.match(r'^\s*[-–]?\s*(млрд|миллиард\w*|млн|миллион\w*|тыс\w*)',after)
            norm = value*(factor(mult[1]) if mult else 1)/factor(unit)
            a = mention(m.start(),int(1900<=value<=2100),unit_match)
            a.extend([m.start(),value])
            add(value,6,a)
            a = a.copy()
            a[10] = norm
            if norm!=value: add(norm,7,a)
            values.append((norm,a))
        if rich:
            from number_words import mentions
            for value,start,end in mentions(text):
                tail=text[end:end+22]
                match=len(tokens&words(tail))+('%' in unit and '%' in tail[:5])
                a=mention(start,2,match)+[start,value]
                norm=value*factor(tail[:12])/factor(unit)
                add(value,18,a)
                if value!=norm:
                    a=a.copy()
                    a[10]=norm
                    add(norm,19,a)
                values.append((norm,a))
    def take_unique(items,n):
        out = {}
        for v,a in sorted(items,key=lambda pair:-pair[1][0]):
            out.setdefault((v,a[1]),(v,a))
        return list(out.values())[:n]
    if fmt=='number' and time_unit:
        e = take_unique(events,48 if rich else 36)
        for k,(d,a) in enumerate(e):
            for f,b in e[:k]:
                if d==f: continue
                start,end = sorted((d,f))
                days = (end-start).days
                months = (end.year-start.year)*12+end.month-start.month
                full = months-(end.day<start.day)
                v = {1:days,2:full,3:days//7,4:full//12}[time_unit]
                add(v,8,a,b)
                if time_unit in (1,2): add(v+1,9,a,b)
                if time_unit==2: add(months,10,a,b)
    if fmt=='number':
        v = take_unique(values,26 if rich else 20)
        for k,(n,a) in enumerate(v):
            for m,b in v[:k]:
                if n==m: continue
                add(abs(n-m),11,a,b)
                add(n+m,12,a,b)
                if min(n,m)>0:
                    ratio = max(n,m)/min(n,m)
                    add(ratio,13,a,b)
                    if '%' in unit:
                        add((ratio-1)*100,14,a,b)
                        add(100/ratio,15,a,b)
    dummy = [-3,len(posts),0,0,0,0,0,0,0]
    add('no_info',16,dummy)
    add('promised',17,dummy)
    matrix = []
    types=[]
    for key,occ in found.items():
        best = max(occ,key=lambda v:v[0])
        op = {o[1] for o in occ}
        if programs:
            # Give each operation a distribution over the answers it can produce.
            support=np.zeros(12)
            family=[0,1,1,2,2,2,3,4,5,5,5,6,7,8,9,9,10,11,3,4]
            for o in occ:
                k=family[o[1]]
                support[k]+=np.exp(np.clip(.4*o[0],-7,7))/(1+o[3])
            types.append(support)
        detail=[]
        if rich:
            for kinds in ((0,), (1,2,3,4,5), (6,7,18,19), (8,9,10), (11,), (12,), (13,14,15)):
                subset=[o for o in occ if o[1] in kinds]
                if not subset:
                    detail.extend([-10,0,20,20,0,0,0])
                    continue
                witness=max(subset,key=lambda o:o[0])
                detail.extend([witness[0],np.log1p(len(subset)),witness[2],witness[3],
                               witness[4],witness[7],witness[10]])
        matrix.append([*detail,*best,len(occ),len(found),len({o[2] for o in occ}),max(o[10] for o in occ),
                       *[j in op for j in range(18)],*flags])
    if trace_keys is not None:
        return {key:sorted(items,key=items.get,reverse=True)[:4] for key,items in traces.items()}
    if programs:
        types=np.array(types,dtype='f')
        types/=np.maximum(types.sum(axis=0,keepdims=True),1e-8)
        return list(found),np.array(matrix,dtype='f'),types
    return list(found),np.array(matrix,dtype='f')

def main():
    train,test = [read(data/f'{part}.csv') for part in ('train','test')]
    questions = pd.concat([train,test])
    gold = {g['id']:g for g in score.load_gold([str(data/'train.csv')])}
    groups = read(data/'train_groups.csv').loc[train.index,'group']
    base = here.parent
    pred = pd.concat([read(base/('arithmetic-dense'+s+'.csv')) for s in ('-oof','')]).loc[questions.index]
    timeline = pd.concat([read(here/('timeline'+s+'.csv')) for s in ('-oof','')]).loc[questions.index]
    corpus = pd.read_parquet(data/'corpus.parquet').set_index('post_id')
    pools = {}
    for i,r in enumerate(questions.itertuples()):
        if r.answer_format not in ('number','date'): continue
        ids = list(dict.fromkeys((pred.evidence.iloc[i]+' '+timeline.evidence.iloc[i]).split()))[:8]
        posts = [(corpus.at[int(j),'text'],date.fromisoformat(str(corpus.at[int(j),'date']))) for j in ids]
        assert all(str(d)<=r.asked_at for _,d in posts)
        pools[i] = candidates(r,posts)

    folds = list(GroupKFold(4).split(train,groups=groups))
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    ranking = {}
    for k,(fit,held) in enumerate(folds):
        xx,yy,weight = [],[],[]
        for i in fit:
            if i not in pools: continue
            keys,x = pools[i]
            g = gold[train.index[i]]
            fmt = g['answer_format']
            target,_ = score.norm(g['answer'],fmt)
            y = [score.correct(score.norm(a,fmt)[0],target,fmt) for a in keys]
            xx.append(x)
            yy.extend(y)
            weight.extend([1/np.sqrt(len(y))]*len(y))
        model = HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=12,
                    min_samples_leaf=40,l2_regularization=7,random_state=42)
        model.fit(np.vstack(xx),yy,sample_weight=weight)
        for i in held:
            if i not in pools: continue
            keys,x = pools[i]
            prob = model.predict_proba(x)[:,1]
            order = np.argsort(-prob,kind='stable')[:12]
            pred.iat[i,pred.columns.get_loc('answer')] = keys[order[0]]
            ranking[questions.index[i]] = [(keys[j],float(prob[j])) for j in order]
        print('fold',k,flush=True)
    import json
    (here/'quantity-ranks.json').write_text(json.dumps(ranking))
    for q,s in [(train,'-oof'),(test,'')]:
        pred.loc[q.index].to_csv(here/('quantities'+s+'.csv'))

if __name__=='__main__':
    main()
